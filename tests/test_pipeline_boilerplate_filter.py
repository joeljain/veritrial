import pandas as pd
from src.service.pipeline import _is_boilerplate_criterion


def test_pipeline_filters_boilerplate_leadin_only():
    assert _is_boilerplate_criterion(
        "Participants must meet all the following inclusion criteria to be eligible for participation in this study:"
    )
    assert not _is_boilerplate_criterion("Age >= 18 years")
    assert not _is_boilerplate_criterion("Patients must have histologically confirmed HER2-positive breast cancer:")
