"""Tests for tedana.decomposition.pca."""

import nibabel as nb
import numpy as np
import pandas as pd

from tedana import io
from tedana.decomposition import tedpca


def test_tedpca_metrics_stay_in_mask(tmp_path):
    """Voxels outside the mask given to tedpca do not affect the PCA metrics."""
    rng = np.random.default_rng(0)
    shape = (8, 8, 8)
    n_voxels = int(np.prod(shape))
    n_vols = 30
    tes = np.array([15.0, 30.0, 45.0])
    mask_img = nb.Nifti1Image(np.ones(shape, dtype=np.uint8), np.eye(4))
    data_cat = 1000 + 20 * rng.standard_normal((n_voxels, len(tes), n_vols))

    # All voxels have three good echoes, but the mask leaves some of them out
    adaptive_mask = np.full(n_voxels, 3)
    mask = np.ones(n_voxels, dtype=bool)
    mask[:100] = False
    other_data_cat = data_cat.copy()
    other_data_cat[~mask] = 1000 + 200 * rng.standard_normal((100, len(tes), n_vols))

    tables = []
    for i_data, data in enumerate((data_cat, other_data_cat)):
        out_dir = tmp_path / f"out-{i_data}"
        out_dir.mkdir()
        io_generator = io.OutputGenerator(mask_img, out_dir=str(out_dir))
        io_generator.register_mask(mask_img)
        tedpca(
            data,
            data.mean(axis=1),
            mask,
            adaptive_mask,
            io_generator,
            tes=tes,
            algorithm=5,
        )
        tables.append(pd.read_table(io_generator.get_name("PCA metrics tsv")))

    pd.testing.assert_frame_equal(tables[0], tables[1])
