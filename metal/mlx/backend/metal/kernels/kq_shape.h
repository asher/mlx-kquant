// Shapes as function constants. A kernel reads a shape through
// KQ_SHAPE(i, rt): function constant 400 + i when the host gives it a value
// of 0 or more at pipeline build (kq_get_kernel_shaped), else rt, the value
// bound at dispatch. A shape known at build folds into the loop bounds,
// guards and divides it feeds, so a small kernel runs as if it were
// instantiated for the shape, with no instantiation added to the metallib.
// The result is the same either way. A kernel that reads any slot reads slot
// 0: kq_get_kernel gives slot 0 the value -1 when the caller gives none,
// since a function that declares a constant builds only with a value.
#pragma once

#include <metal_stdlib>

#define KQ_SHAPE_SLOT(i)                                        \
  constant int kq_shape##i##_fc [[function_constant(400 + i)]]; \
  constant int kq_shape##i =                                    \
      is_function_constant_defined(kq_shape##i##_fc) ? kq_shape##i##_fc : -1;

KQ_SHAPE_SLOT(0)
KQ_SHAPE_SLOT(1)
KQ_SHAPE_SLOT(2)
KQ_SHAPE_SLOT(3)
KQ_SHAPE_SLOT(4)
KQ_SHAPE_SLOT(5)
KQ_SHAPE_SLOT(6)
KQ_SHAPE_SLOT(7)

#define KQ_SHAPE(i, rt) (kq_shape##i >= 0 ? kq_shape##i : int(rt))
