"""Compressible Neo-Hookean hyperelasticity (Simcoon NEOHC) in FP64."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ._typing import kernel
from ._validation import checked_field

Float64: Any = wp.float64
VoigtVector: Any = wp.types.vector(6, Float64)
VoigtIndices: Any = wp.types.vector(6, wp.int32)
Tensor3D: Any = wp.mat33d
VoigtMatrix: Any = wp.types.matrix((6, 6), Float64)

if TYPE_CHECKING:
    from collections.abc import Callable

    Array1D = Array2D = Array3D = Any
else:
    Array1D = wp.array[Float64]
    Array2D = wp.array2d[Float64]
    Array3D = wp.array3d[Float64]


def eigensystem(
    scalar: Callable[..., Any], tensor: Callable[[], Any], sqrt: Callable[..., Any]
) -> Callable[..., Any]:
    """Jacobi rotations of a symmetric tensor, including coincident eigenvalues."""

    def diagonalize(stretch: Any):
        one = scalar(1.0)
        two = scalar(2.0)
        basis = tensor()
        for i in range(3):
            basis[i, i] = one
        for _sweep in range(7):
            for i in range(2):
                for j in range(i + 1, 3):
                    off = stretch[i, j]
                    if abs(off) < scalar(1e-16):
                        continue
                    cotangent = (stretch[j, j] - stretch[i, i]) / (two * off)
                    sign = one if cotangent >= scalar(0.0) else -one
                    tangent = sign / (
                        abs(cotangent) + sqrt(one + cotangent * cotangent)
                    )
                    cosine = one / sqrt(one + tangent * tangent)
                    sine = tangent * cosine
                    stretch[i, i] = stretch[i, i] - tangent * off
                    stretch[j, j] = stretch[j, j] + tangent * off
                    stretch[i, j] = scalar(0.0)
                    stretch[j, i] = scalar(0.0)
                    other = 3 - i - j
                    left = cosine * stretch[other, i] - sine * stretch[other, j]
                    right = sine * stretch[other, i] + cosine * stretch[other, j]
                    stretch[other, i] = left
                    stretch[i, other] = left
                    stretch[other, j] = right
                    stretch[j, other] = right
                    for k in range(3):
                        x = basis[k, i]
                        y = basis[k, j]
                        basis[k, i] = cosine * x - sine * y
                        basis[k, j] = sine * x + cosine * y
        return basis, stretch

    return diagonalize


def logarithmic_strain(
    scalar: Callable[..., Any],
    vector: Callable[[], Any],
    tensor: Callable[[], Any],
    log: Callable[..., Any],
    diagonalize: Callable[..., Any],
) -> Callable[..., Any]:
    """Return engineering components of ½ log(Fᵀ F) using Jacobi rotations."""

    def hencky(gradient: Any):
        stretch = tensor()
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    stretch[i, j] = stretch[i, j] + gradient[k, i] * gradient[k, j]
        basis, values = diagonalize(stretch)
        result = vector()
        for k in range(3):
            value = log(values[k, k])
            for i in range(3):
                result[i] = result[i] + scalar(0.5) * value * basis[i, k] * basis[i, k]
            result[3] = result[3] + value * basis[0, k] * basis[1, k]
            result[4] = result[4] + value * basis[0, k] * basis[2, k]
            result[5] = result[5] + value * basis[1, k] * basis[2, k]
        return result, basis, values

    return hencky


_diagonalize = wp.func(eigensystem(Float64, Tensor3D, wp.sqrt))
_log_strain = wp.func(
    logarithmic_strain(Float64, VoigtVector, Tensor3D, wp.log, _diagonalize)
)


@wp.func
def hencky_log_strain(deformation_gradient: Tensor3D) -> VoigtVector:
    """Return 0.5 log(FᵀF) in engineering Voigt order (xx, yy, zz, xy, xz, yz)."""
    strain, _basis, _stretch = _log_strain(deformation_gradient)
    return strain


@wp.func
def neohc_cauchy_and_pk1(
    shear_modulus: Float64, bulk_modulus: Float64, deformation_gradient: Tensor3D
):
    r"""Return Cauchy and first Piola stresses and the factors for the tangent.

    For :math:`J=\det F>0` and :math:`B=FF^\mathsf{T}` (``b_left``),

    .. math::

        \sigma=\mu J^{-5/3}\mathrm{dev}(B)+K\log(J)I,\qquad
        P=J\sigma F^{-\mathsf{T}}.

    The first return value is zero for an inadmissible deformation.
    """
    jacobian = wp.determinant(deformation_gradient)
    if not (jacobian > Float64(0.0)):
        return (
            0,
            VoigtVector(Float64(0.0)),
            Tensor3D(),
            Tensor3D(),
            Float64(0.0),
            Float64(0.0),
            Float64(0.0),
            Float64(0.0),
        )
    b_left = deformation_gradient * wp.transpose(deformation_gradient)
    trace = b_left[0, 0] + b_left[1, 1] + b_left[2, 2]
    scaled_shear = shear_modulus * wp.pow(jacobian, Float64(-2.0) / Float64(3.0))
    vol_stress = bulk_modulus * jacobian * wp.log(jacobian)
    inverse_transpose = wp.transpose(wp.inverse(deformation_gradient))
    first_piola = deformation_gradient * scaled_shear + inverse_transpose * (
        vol_stress - scaled_shear * trace / Float64(3.0)
    )
    cauchy = VoigtVector(
        (scaled_shear * (b_left[0, 0] - trace / Float64(3.0)) + vol_stress) / jacobian,
        (scaled_shear * (b_left[1, 1] - trace / Float64(3.0)) + vol_stress) / jacobian,
        (scaled_shear * (b_left[2, 2] - trace / Float64(3.0)) + vol_stress) / jacobian,
        (scaled_shear * b_left[0, 1]) / jacobian,
        (scaled_shear * b_left[0, 2]) / jacobian,
        (scaled_shear * b_left[1, 2]) / jacobian,
    )
    return (
        1,
        cauchy,
        first_piola,
        inverse_transpose,
        jacobian,
        scaled_shear,
        vol_stress,
        trace,
    )


@wp.func
def neohc_work_increment(
    shear_modulus: Float64,
    bulk_modulus: Float64,
    deformation_gradient: Tensor3D,
    previous_gradient: Tensor3D,
    strain_increment: VoigtVector,
) -> Float64:
    r"""Integrate elastic work using the reference log-strain frame.

    For :math:`C=F^\mathsf{T} F` (``c_right``), the Hencky strain is
    :math:`E_H=\tfrac12\log C`. Use the rotated Kirchhoff stress at both
    endpoints, :math:`\Delta W=\tfrac12(\tau_n+\tau_{n+1}):\Delta E_H`.
    """
    jacobian = wp.determinant(deformation_gradient)
    previous_jacobian = wp.determinant(previous_gradient)
    c_right = wp.transpose(deformation_gradient) * deformation_gradient
    c_right_old = wp.transpose(previous_gradient) * previous_gradient
    trace = c_right[0, 0] + c_right[1, 1] + c_right[2, 2]
    previous_trace = c_right_old[0, 0] + c_right_old[1, 1] + c_right_old[2, 2]
    mu = shear_modulus * wp.pow(jacobian, Float64(-2.0) / Float64(3.0))
    mu0_bar = shear_modulus * wp.pow(previous_jacobian, Float64(-2.0) / Float64(3.0))
    vol_stress = bulk_modulus * jacobian * wp.log(jacobian)
    vol_stress_old = bulk_modulus * previous_jacobian * wp.log(previous_jacobian)
    t00 = mu * (c_right[0, 0] - trace / Float64(3.0)) + vol_stress
    t11 = mu * (c_right[1, 1] - trace / Float64(3.0)) + vol_stress
    t22 = mu * (c_right[2, 2] - trace / Float64(3.0)) + vol_stress
    t01 = mu * c_right[0, 1]
    t02 = mu * c_right[0, 2]
    t12 = mu * c_right[1, 2]
    s00 = mu0_bar * (c_right_old[0, 0] - previous_trace / Float64(3.0)) + vol_stress_old
    s11 = mu0_bar * (c_right_old[1, 1] - previous_trace / Float64(3.0)) + vol_stress_old
    s22 = mu0_bar * (c_right_old[2, 2] - previous_trace / Float64(3.0)) + vol_stress_old
    s01 = mu0_bar * c_right_old[0, 1]
    s02 = mu0_bar * c_right_old[0, 2]
    s12 = mu0_bar * c_right_old[1, 2]
    return Float64(0.5) * (
        (t00 + s00) * strain_increment[0]
        + (t11 + s11) * strain_increment[1]
        + (t22 + s22) * strain_increment[2]
        + (t01 + s01) * strain_increment[3]
        + (t02 + s02) * strain_increment[4]
        + (t12 + s12) * strain_increment[5]
    )


@wp.func
def neohc_material_tangent(
    shear_modulus: Float64, bulk_modulus: Float64, deformation_gradient: Tensor3D
) -> VoigtMatrix:
    """Material tangent dS/dE in Voigt order matching Simcoon NEOHC."""
    jacobian = wp.determinant(deformation_gradient)
    inverse_gradient = wp.inverse(deformation_gradient)
    c_inv = inverse_gradient * wp.transpose(inverse_gradient)  # ty: ignore[unsupported-operator]
    b_left = deformation_gradient * wp.transpose(deformation_gradient)
    trace = b_left[0, 0] + b_left[1, 1] + b_left[2, 2]
    scaled_shear = shear_modulus * wp.pow(jacobian, Float64(-2.0) / Float64(3.0))
    vol_stress = bulk_modulus * jacobian * wp.log(jacobian)
    c_bulk = (
        vol_stress
        + bulk_modulus * jacobian
        + Float64(2.0) * scaled_shear * trace / Float64(9.0)
    )
    c_iso = scaled_shear * trace / Float64(3.0) - vol_stress
    tangent = VoigtMatrix(Float64(0.0))
    voigt_rows = VoigtIndices(0, 1, 2, 0, 0, 1)
    voigt_columns = VoigtIndices(0, 1, 2, 1, 2, 2)
    for r in range(6):
        i = voigt_rows[r]
        tensor_column = voigt_columns[r]
        inverse_row = c_inv[i, tensor_column]
        for s in range(6):
            k = voigt_rows[s]
            m = voigt_columns[s]
            inverse_column = c_inv[k, m]
            diag_r = inverse_column if i == tensor_column else Float64(0.0)
            diag_s = inverse_row if k == m else Float64(0.0)
            tangent[r, s] = (
                c_bulk * inverse_row * inverse_column
                - (Float64(2.0) * scaled_shear / Float64(3.0)) * (diag_r + diag_s)
                + c_iso
                * (
                    c_inv[i, k] * c_inv[tensor_column, m]
                    + c_inv[i, m] * c_inv[tensor_column, k]
                )
            )
    return tangent


@kernel
def _neohc_batch_kernel(
    shear_modulus: Float64,
    bulk_modulus: Float64,
    gradients: wp.array[Tensor3D],
    previous_gradients: wp.array[Tensor3D],
    previous_work: Array2D,
    cauchy_out: Array2D,
    strain_out: Array2D,
    work_out: Array2D,
    tang_out: Array3D,
    failure_flag: wp.array[wp.int32],
) -> None:
    point = wp.tid()
    deformation_gradient = gradients[point]
    previous_gradient = previous_gradients[point]
    ok, cauchy, _pk1, _inverse_transpose, _jacobian, _mu, _v, _tr = (
        neohc_cauchy_and_pk1(shear_modulus, bulk_modulus, deformation_gradient)
    )
    if ok == 0 or not (wp.determinant(previous_gradient) > Float64(0.0)):
        wp.atomic_max(failure_flag, 0, 1)  # ty: ignore[invalid-argument-type]
        return
    e_new = hencky_log_strain(deformation_gradient)
    e_old = hencky_log_strain(previous_gradient)
    strain_increment = e_new - e_old
    work_increment = neohc_work_increment(
        shear_modulus,
        bulk_modulus,
        deformation_gradient,
        previous_gradient,
        strain_increment,
    )
    tangent = neohc_material_tangent(shear_modulus, bulk_modulus, deformation_gradient)
    for k in range(6):
        cauchy_out[k, point] = cauchy[k]
        strain_out[k, point] = e_new[k]
    work_out[0, point] = previous_work[0, point] + work_increment
    work_out[1, point] = previous_work[1, point] + work_increment
    work_out[2, point] = previous_work[2, point]
    work_out[3, point] = previous_work[3, point]
    for i in range(6):
        for j in range(6):
            tang_out[i, j, point] = tangent[i, j]


def neohc_trial(
    props: np.ndarray,
    F_new: np.ndarray,  # ruff: ignore[non-lowercase-parameter-name]  # Preserve public deformation-gradient keywords.
    F_old: np.ndarray,  # ruff: ignore[non-lowercase-parameter-name]  # Preserve public deformation-gradient keywords.
    work_old: np.ndarray,
    *,
    device: str = "cuda:0",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate NEOHC batch on Warp. F_new/F_old have shape (N, 3, 3)."""
    parameters = checked_field("props", props, (2,))
    if not np.isfinite(parameters).all() or not (
        parameters[0] > 0.0 and parameters[1] > 0.0
    ):
        msg = "NEOHC requires 2 positive properties [mu, kappa]"
        raise ValueError(msg)
    gradient_shape = np.shape(F_new)
    point_count = gradient_shape[0] if gradient_shape else 0
    new_gradient = checked_field("F_new", F_new, (point_count, 3, 3))
    old_gradient = checked_field("F_old", F_old, (point_count, 3, 3))
    work_old = checked_field("work_old", work_old, (4, point_count))
    gradient_device = wp.array(new_gradient, dtype=Tensor3D, device=device)
    grad_old_dev = wp.array(old_gradient, dtype=Tensor3D, device=device)
    previous_work = wp.array(work_old, dtype=Float64, device=device)
    stress_device = wp.empty((6, point_count), dtype=Float64, device=device)
    strain_device = wp.empty((6, point_count), dtype=Float64, device=device)
    work_device = wp.empty((4, point_count), dtype=Float64, device=device)
    tangent_device = wp.empty((6, 6, point_count), dtype=Float64, device=device)
    failure_flag = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        _neohc_batch_kernel,
        point_count,
        inputs=[
            Float64(parameters[0]),
            Float64(parameters[1]),
            gradient_device,
            grad_old_dev,
            previous_work,
            stress_device,
            strain_device,
            work_device,
            tangent_device,
            failure_flag,
        ],
        device=device,
    )
    if int(failure_flag.numpy()[0]):
        msg = "NEOHC encountered non-positive Jacobian"
        raise RuntimeError(msg)
    return (
        stress_device.numpy(),
        strain_device.numpy(),
        work_device.numpy(),
        tangent_device.numpy(),
    )
