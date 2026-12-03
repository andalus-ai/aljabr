/**
 * aljabr_metal_elementwise.h — Metal elementwise public kernels.
 */

#ifndef ALJABR_METAL_ELEMENTWISE_H
#define ALJABR_METAL_ELEMENTWISE_H

#import <Foundation/Foundation.h>

void aljabr_metal_elementwise_set_enabled(BOOL enabled);
int aljabr_metal_sin(void *out, const void *x, int N);
int aljabr_metal_cos(void *out, const void *x, int N);

#endif
