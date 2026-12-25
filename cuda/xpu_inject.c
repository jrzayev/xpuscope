// Created by Javid Rzayev

#include <stdint.h>
#include <stdlib.h>
#include <cupti.h>
#include <unistd.h>

#define BUF_SIZE (512 * 1024)

static CUpti_SubscriberHandle sub;

__attribute__((noinline)) void xpu_launch(uint32_t id)
{
	asm volatile("" :: "r"(id));
}

__attribute__((noinline)) void xpu_done(uint32_t id, uint64_t ns, const char *name)
{
	asm volatile("" :: "r"(id), "r"(ns), "r"(name));
}

static void CUPTIAPI on_api(void *user, CUpti_CallbackDomain domain,
			    CUpti_CallbackId cbid, const void *data)
{
	const CUpti_CallbackData *cb = data;

	if (cb->callbackSite == CUPTI_API_ENTER)
		xpu_launch(cb->correlationId);
}

static void CUPTIAPI on_buffer_request(uint8_t **buf, size_t *size, size_t *max_records)
{
	*buf = aligned_alloc(8, BUF_SIZE);
	*size = *buf ? BUF_SIZE : 0;
	*max_records = 0;
}

static void CUPTIAPI on_buffer_done(CUcontext ctx, uint32_t stream, uint8_t *buf,
				    size_t size, size_t valid)
{
	CUpti_Activity *rec = NULL;

	while (cuptiActivityGetNextRecord(buf, valid, &rec) == CUPTI_SUCCESS) {
		if (rec->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)
			continue;
		const CUpti_ActivityKernel9 *k = (const CUpti_ActivityKernel9 *)rec;

		xpu_done(k->correlationId, k->end - k->start, k->name);
	}
	free(buf);
}

static void on_exit_flush(void)
{
	cuptiActivityFlushAll(1);
	if (getenv("XPU_HOLD"))
		sleep(30);
}

int InitializeInjection(void)
{
	cuptiSubscribe(&sub, on_api, NULL);
	cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API,
			    CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000);
	cuptiActivityRegisterCallbacks(on_buffer_request, on_buffer_done);
	cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
	atexit(on_exit_flush);
	return 1;
}
