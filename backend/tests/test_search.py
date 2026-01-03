"""Search behavior over a small indexed library."""

from datetime import date
from pathlib import Path

import pytest

from fakes import FakeVision
from media_factory import BLUE, GREEN, RED, write_image, write_video
from vme.db.models import MediaKind
from vme.media.images import load_rgb
from vme.search.filters import SearchFilters
from vme.search.results import ImageScope, SearchOutcome
from vme.services import Services


@pytest.fixture
def library(services: Services, photos: Path, import_folder) -> dict[str, int]:  # type: ignore[no-untyped-def]
    write_image(photos / "red.jpg", RED, seed=1)
    write_image(photos / "red-cup.jpg", RED, seed=2, marker="cup")
    write_image(photos / "green-dog.jpg", GREEN, seed=3, marker="dog", size=(240, 320))
    write_image(photos / "blue.jpg", BLUE, seed=4)
    write_video(photos / "clip.mp4", [GREEN, BLUE])
    import_folder(photos)
    return {c.media.filename: c.media.id for c in services.library.page(SearchFilters()).items}


def names(outcome: SearchOutcome, library: dict[str, int]) -> list[str]:
    by_id = {media_id: name for name, media_id in library.items()}
    return [by_id[result.media_id] for result in outcome.results]


def test_text_search_ranks_by_content(services: Services, library: dict[str, int]) -> None:
    found = names(services.search.by_text("something red", SearchFilters(), 2), library)
    assert set(found) == {"red.jpg", "red-cup.jpg"}


def test_naming_an_object_favors_media_containing_it(
    services: Services, library: dict[str, int]
) -> None:
    outcome = services.search.by_text("find images of a red mug", SearchFilters(), 5)
    assert outcome.recognized_objects == ("cup",)
    assert names(outcome, library)[0] == "red-cup.jpg"
    assert [region.label for region in outcome.results[0].regions] == ["cup"]


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"objects": ["cup"]}, {"red-cup.jpg"}),
        ({"objects": ["cup", "dog"]}, set()),
        ({"objects": ["cup", "dog"], "object_match": "any"}, {"red-cup.jpg", "green-dog.jpg"}),
        ({"objects": ["cup"], "min_confidence": 0.95}, set()),
        ({"kind": MediaKind.VIDEO}, {"clip.mp4"}),
        ({"orientation": "portrait"}, {"green-dog.jpg"}),
        ({"captured_to": date(2000, 1, 1)}, set()),
    ],
)
def test_filters_constrain_browsing_and_search_alike(
    services: Services,
    library: dict[str, int],
    filters: dict[str, object],
    expected: set[str],
) -> None:
    parsed = SearchFilters.model_validate(filters)
    page = services.library.page(parsed)
    assert {card.media.filename for card in page.items} == expected
    assert page.total == len(expected)
    assert set(names(services.search.by_text("blue", parsed, 10), library)) == expected


def test_video_results_point_to_the_matching_moment(
    services: Services, library: dict[str, int]
) -> None:
    only_video = SearchFilters(kind=MediaKind.VIDEO)
    (result,) = services.search.by_text("blue", only_video, 5).results
    best = max(result.moments, key=lambda moment: moment.similarity)
    assert best.timestamp_ms == 2100
    assert result.frame_id == best.frame_id


def test_search_by_example_image(
    services: Services, library: dict[str, int], tmp_path: Path
) -> None:
    example = load_rgb(write_image(tmp_path / "example.png", BLUE, seed=50))
    outcome = services.search.by_image(example, ImageScope.SCENE, SearchFilters(), 1)
    assert names(outcome, library)[0] in {"blue.jpg", "clip.mp4"}
    assert outcome.results[0].score > 0.95

    objects = services.search.by_image(example, ImageScope.OBJECT, SearchFilters(), 10)
    assert set(names(objects, library)) == {"red-cup.jpg", "green-dog.jpg"}


def test_similar_items_leave_out_the_item_itself(
    services: Services, library: dict[str, int]
) -> None:
    outcome = services.search.similar_to_media(library["red.jpg"], 10)
    assert "red.jpg" not in names(outcome, library)
    assert names(outcome, library)[0] == "red-cup.jpg"


def test_results_are_cached_until_the_library_changes(
    services: Services, vision: FakeVision, library: dict[str, int]
) -> None:
    assert not services.search.by_text("red", SearchFilters(), 5).cached
    assert services.search.by_text("red", SearchFilters(), 5).cached
    services.library.delete([library["red.jpg"]])
    fresh = services.search.by_text("red", SearchFilters(), 5)
    assert not fresh.cached
    assert "red.jpg" not in names(fresh, library)
    assert vision.text_calls == 1  # The query's own embedding is still valid.


def test_an_empty_library_returns_nothing(services: Services) -> None:
    outcome = services.search.by_text("anything with a dog", SearchFilters(), 10)
    assert (outcome.results, outcome.total) == ([], 0)
    assert services.objects.categories() == []
    assert services.library.duplicates(6).near == []


def test_object_catalog(services: Services, library: dict[str, int]) -> None:
    categories = {c.label: (c.media_count, c.occurrences) for c in services.objects.categories()}
    assert categories == {"cup": (1, 1), "dog": (1, 1)}
    page = services.objects.occurrences("cup")
    assert (page.total, page.items[0].media.filename) == (1, "red-cup.jpg")
