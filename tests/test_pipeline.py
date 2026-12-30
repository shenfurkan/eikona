import unittest

from tests.adjustments import TestAdjustments
from tests.color_transfer import TestColorTransfer
from tests.creative_effects import TestCreativeEffects
from tests.gui_basics import TestGuiBasics
from tests.gui_render_pipeline import TestGuiRenderPipeline
from tests.masks_luts import TestMasksLuts
from tests.mathematical_filters import TestMathematicalFilters
from tests.pipeline_composition import TestPipelineComposition
from tests.quality_benchmark import TestQualityBenchmark

__all__ = [
    "TestAdjustments",
    "TestColorTransfer",
    "TestCreativeEffects",
    "TestGuiBasics",
    "TestGuiRenderPipeline",
    "TestMasksLuts",
    "TestMathematicalFilters",
    "TestPipelineComposition",
    "TestQualityBenchmark",
]


if __name__ == "__main__":
    unittest.main()
