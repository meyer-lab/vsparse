# API reference

## Core arrays & functions

```{eval-rst}
.. autoclass:: vsparse.VCSCArray
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

.. autoclass:: vsparse.VCSRArray
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

.. autofunction:: vsparse.sampled_dot

.. autoclass:: vsparse.VCSStats
   :members:
```

## Normalized views & recipes

```{eval-rst}
.. autoclass:: vsparse.Recipe
   :members:

.. autoclass:: vsparse.VCSRArrayNormalized
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

.. autoclass:: vsparse.VCSCArrayNormalized
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:
```

## CUDA & GPU streaming

```{eval-rst}
.. autoclass:: vsparse.CudaNormalizedView
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: vsparse.CudaStreamedView
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: vsparse.open_gpu_stream

.. autofunction:: vsparse.cuda_is_available
```

## AnnData integration & I/O

```{eval-rst}
.. autoclass:: vsparse.VCSCAnnData
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: vsparse.load_packed

.. autofunction:: vsparse.from_anndata

.. autofunction:: vsparse.to_layer
```
