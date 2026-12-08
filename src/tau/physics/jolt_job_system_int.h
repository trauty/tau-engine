#pragma once

// clang-format off
#include <Jolt/Jolt.h>
#include "Jolt/Core/Core.h"
#include "Jolt/Core/JobSystem.h"
#include <Jolt/Core/FixedSizeFreeList.h>
#include <Jolt/Core/JobSystemWithBarrier.h>
// clang-format on

#include "tau/jobs.h"

namespace tau
{
    class jolt_job_system_integration_t : public JPH::JobSystemWithBarrier
    {
      public:
        static constexpr JPH::uint MAX_JOBS = 2048;

        jolt_job_system_integration_t();
        // drains its own queued lambdas: they hold jobs that live in m_jobs
        ~jolt_job_system_integration_t() override;

        virtual int GetMaxConcurrency() const override;
        virtual JPH::JobHandle CreateJob(const char* in_name, JPH::ColorArg in_color,
                                         const JPH::JobSystem::JobFunction& in_job_func,
                                         JPH::uint32 in_num_deps = 0) override;
        virtual void QueueJob(JPH::JobSystem::Job* in_job) override;
        virtual void QueueJobs(JPH::JobSystem::Job** in_jobs, JPH::uint32 in_num_jobs) override;
        virtual void FreeJob(JPH::JobSystem::Job* in_job) override;

      private:
        JPH::FixedSizeFreeList<JPH::JobSystem::Job> m_jobs;
        // kicked lambdas not run yet; the barrier may have run their job already
        tau::jobs::counter_t m_queued;
    };
} // namespace tau
