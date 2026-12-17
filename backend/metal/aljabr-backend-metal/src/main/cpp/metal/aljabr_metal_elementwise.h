/**
 * aljabr_metal_elementwise.h — Metal elementwise public kernels.
 */

#ifndef ALJABR_METAL_ELEMENTWISE_H
#define ALJABR_METAL_ELEMENTWISE_H

#import <Foundation/Foundation.h>
#include <stdint.h>

void aljabr_metal_elementwise_set_enabled(BOOL enabled);
int aljabr_metal_sin(void *out, const void *x, int N);
int aljabr_metal_cos(void *out, const void *x, int N);
int aljabr_metal_where_f32(void *out, const void *condition,
                           const void *selected, const void *otherwise,
                           const uint64_t *metadata, uint64_t conditionBytes,
                           uint64_t selectedBytes, uint64_t otherwiseBytes,
                           int rank, int N);

#endif
