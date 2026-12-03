/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "io_queue.h"
#include "common/nixl_log.h"
#include <aio.h>
#include <cerrno>

#define MAX_IO_SUBMIT_BATCH_SIZE 64
#define MAX_IO_CHECK_COMPLETED_BATCH_SIZE 64

struct nixlPosixAioIO {
public:
    nixlPosixIOQueueDoneCb clb_;
    void *ctx_;
    struct aiocb aio_;
    bool read_;
};

class nixlPosixIOQueueAIO : public nixlPosixIOQueueImpl<nixlPosixAioIO> {
public:
    nixlPosixIOQueueAIO(uint32_t ios_pool_size, uint32_t kernel_queue_size)
        : nixlPosixIOQueueImpl<nixlPosixAioIO>(ios_pool_size, kernel_queue_size) {}

    virtual nixl_status_t
    post(void) override;
    virtual nixl_status_t
    enqueue(int fd,
            void *buf,
            size_t len,
            off_t offset,
            bool read,
            nixlPosixIOQueueDoneCb clb,
            void *ctx) override;
    virtual nixl_status_t
    poll(void) override;
    virtual ~nixlPosixIOQueueAIO() override;

protected:
    nixl_status_t
    doCheckCompleted(void);

    std::list<nixlPosixAioIO *> ios_in_flight_;
};

nixlPosixIOQueueAIO::~nixlPosixIOQueueAIO() {
    for (auto &io : ios_) {
        if (io.aio_.aio_fildes != 0) {
            aio_cancel(io.aio_.aio_fildes, &io.aio_);
        }
    }
}

nixl_status_t
nixlPosixIOQueueAIO::enqueue(int fd,
                             void *buf,
                             size_t len,
                             off_t offset,
                             bool read,
                             nixlPosixIOQueueDoneCb clb,
                             void *ctx) {
    if (free_ios_.empty()) {
        NIXL_ERROR << "No more free blocks available";
        return NIXL_ERR_NOT_ALLOWED;
    }

    nixlPosixAioIO *io = free_ios_.front();
    free_ios_.pop_front();

    io->clb_ = clb;
    io->ctx_ = ctx;
    io->read_ = read;
    io->aio_.aio_fildes = fd;
    io->aio_.aio_buf = buf;
    io->aio_.aio_nbytes = len;
    io->aio_.aio_offset = offset;

    ios_to_submit_.push_back(io);

    return NIXL_SUCCESS;
}

// Note: post() must return NIXL_IN_PROG in case of success
nixl_status_t
nixlPosixIOQueueAIO::post(void) {
    if (ios_to_submit_.empty()) {
        return NIXL_IN_PROG; // No blocks to submit
    }

    int num_ios = std::min(MAX_IO_SUBMIT_BATCH_SIZE, (int)ios_to_submit_.size());
    for (int i = 0; i < num_ios; i++) {
        nixlPosixAioIO *io = ios_to_submit_.front();
        int ret;
        if (io->read_) {
            ret = aio_read(&io->aio_);
        } else {
            ret = aio_write(&io->aio_);
        }

        const int error = ret < 0 ? errno : 0;
        if (error == EAGAIN || error == EINTR) {
            break; // Keep the entry queued and retry after reaping completions.
        }

        if (error) {
            NIXL_ERROR << "aio_submit failed: " << nixl_strerror(error);
            if (io->clb_) {
                io->clb_(io->ctx_, 0, error);
            }
            free_ios_.splice(free_ios_.end(), ios_to_submit_, ios_to_submit_.begin());
        } else {
            ios_in_flight_.splice(ios_in_flight_.end(), ios_to_submit_, ios_to_submit_.begin());
        }
    }

    return NIXL_IN_PROG;
}

inline nixl_status_t
nixlPosixIOQueueAIO::doCheckCompleted(void) {
    if (ios_in_flight_.empty()) {
        return NIXL_SUCCESS; // No blocks in flight
    }

    int budget = MAX_IO_CHECK_COMPLETED_BATCH_SIZE;
    for (auto it = ios_in_flight_.begin(); it != ios_in_flight_.end() && budget > 0; --budget) {
        const auto current = it++;
        nixlPosixAioIO *io = *current;
        const int status = aio_error(&io->aio_);
        if (status == EINPROGRESS) {
            // Retry this entry on the next poll; other entries can already be done.
            continue;
        }

        // aio_return must be called once per completed operation, including failed I/O.
        const ssize_t ret = aio_return(&io->aio_);
        const bool full_io = ret == static_cast<ssize_t>(io->aio_.aio_nbytes);
        const int error = status != 0 ? status : (full_io ? 0 : EIO);
        if (io->clb_) {
            io->clb_(io->ctx_, error ? 0 : static_cast<uint32_t>(ret), error);
        }
        free_ios_.splice(free_ios_.end(), ios_in_flight_, current);
    }

    return ios_in_flight_.empty() ? NIXL_SUCCESS : NIXL_IN_PROG;
}

nixl_status_t
nixlPosixIOQueueAIO::poll(void) {
    post();
    const auto status = doCheckCompleted();
    return ios_to_submit_.empty() ? status : NIXL_IN_PROG;
}

std::unique_ptr<nixlPosixIOQueue>
nixlPosixIOQueueAIOCreate(uint32_t ios_pool_size, uint32_t kernel_queue_size) {
    return std::make_unique<nixlPosixIOQueueAIO>(ios_pool_size, kernel_queue_size);
}
