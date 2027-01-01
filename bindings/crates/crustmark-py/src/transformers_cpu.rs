//! Preserve the CPU constant until Alef binds unit variants of mixed enums.

use pyo3::prelude::*;

use crate::TransformersPrf;

pub(crate) fn register(py: Python<'_>) -> PyResult<()> {
    let cpu = TransformersPrf::from(crustmark::TransformersPrf::TorchCpuMt19937);
    py.get_type::<TransformersPrf>().setattr("TORCH_CPU_MT19937", cpu)
}
