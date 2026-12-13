import argparse
import csv
from dataclasses import dataclass
import logging
import os

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(module)s:%(lineno)d - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


@dataclass
class ArgParseArguments:
    output_folder: str


def parse_arguments() -> ArgParseArguments:
    # defaults values if not provided:
    # output_folder: "dataset"
    parser = argparse.ArgumentParser(
        description="Regenerate classes.txt after images were deleted from the dataset folder."
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default="dataset",
        help="The dataset folder containing the images and classes.txt.",
    )

    args = parser.parse_args()
    return ArgParseArguments(
        output_folder=args.output_folder,
    )


CLASSES_COLUMNS = ["num", "search_term", "title", "image_paths"]


@dataclass
class ClassRow:
    num: str  # as read from the file; only used to keep class-to-link.txt in step, regenerated on write
    search_term: str
    title: str
    image_paths: list[str]


def read_classes(classes_file_path: str) -> list[ClassRow]:
    # files from before the search_term column read with an empty search term
    with open(classes_file_path, "r", encoding="utf-8", newline="") as classes_file:
        reader = csv.DictReader(classes_file)
        return [
            ClassRow(
                num=row["num"],
                search_term=row.get("search_term") or "",
                title=row["title"],
                image_paths=[p for p in row["image_paths"].split("|") if p],
            )
            for row in reader
        ]


def remove_missing_images(classes: list[ClassRow], output_folder: str) -> list[ClassRow]:
    cleaned_classes = []
    for class_row in classes:
        existing_paths = [
            p for p in class_row.image_paths if os.path.isfile(os.path.join(output_folder, p))
        ]
        removed = len(class_row.image_paths) - len(existing_paths)
        if removed:
            logger.debug(f"'{class_row.title}': {removed} image(s) deleted, {len(existing_paths)} left")

        if not existing_paths:
            logger.info(f"Dropping class '{class_row.title}': no images left")
            continue

        cleaned_classes.append(
            ClassRow(class_row.num, class_row.search_term, class_row.title, existing_paths)
        )
    return cleaned_classes


def write_csv(file_path: str, columns: list[str], rows: list[list]) -> None:
    # write to a temp file then swap it in, so a crash never leaves a half-written file
    temp_file_path = f"{file_path}.tmp"
    with open(temp_file_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
    os.replace(temp_file_path, file_path)


def write_classes(classes: list[ClassRow], classes_file_path: str) -> None:
    write_csv(
        classes_file_path,
        CLASSES_COLUMNS,
        [
            [class_num, class_row.search_term, class_row.title, "|".join(class_row.image_paths)]
            for class_num, class_row in enumerate(classes)
        ],
    )


def migrate_classes_file(classes_file_path: str) -> None:
    # adds the search_term column (empty for existing rows) to a classes.txt written before it existed;
    # nothing else changes, numbers stay the same
    if not os.path.isfile(classes_file_path) or os.path.getsize(classes_file_path) == 0:
        return
    with open(classes_file_path, "r", encoding="utf-8", newline="") as f:
        columns = next(csv.reader(f))
    if columns == CLASSES_COLUMNS:
        return
    logger.info(f"Adding search_term column to {classes_file_path}")
    write_csv(
        classes_file_path,
        CLASSES_COLUMNS,
        [
            [c.num, c.search_term, c.title, "|".join(c.image_paths)]
            for c in read_classes(classes_file_path)
        ],
    )


def update_class_to_link(classes: list[ClassRow], class_to_link_file_path: str) -> None:
    # renumber class-to-link.txt the same way as classes.txt, and drop links of removed classes
    if not os.path.isfile(class_to_link_file_path):
        return
    with open(class_to_link_file_path, "r", encoding="utf-8", newline="") as f:
        links_by_old_num = {row["num"]: row["link"] for row in csv.DictReader(f)}

    new_num_by_old_num = {class_row.num: class_num for class_num, class_row in enumerate(classes)}
    rows = [
        [new_num_by_old_num[old_num], link]
        for old_num, link in links_by_old_num.items()
        if old_num in new_num_by_old_num
    ]
    write_csv(class_to_link_file_path, ["num", "link"], sorted(rows))


def log_unreferenced_images(classes: list[ClassRow], output_folder: str) -> None:
    # images in the folder that no class points to (e.g. left over from a previous run)
    referenced = {p for class_row in classes for p in class_row.image_paths}
    unreferenced = [
        f for f in os.listdir(output_folder) if f.endswith(".jpg") and f not in referenced
    ]
    if unreferenced:
        logger.warning(f"{len(unreferenced)} image(s) in the folder are not in classes.txt")


if __name__ == "__main__":
    arguments: ArgParseArguments = parse_arguments()
    logger.debug(f"Output folder: {arguments.output_folder}")

    classes_file_path = os.path.join(arguments.output_folder, "classes.txt")
    class_to_link_file_path = os.path.join(arguments.output_folder, "class-to-link.txt")

    classes = read_classes(classes_file_path)
    total_images_before = sum(len(c.image_paths) for c in classes)
    logger.info(f"Read {len(classes)} classes with {total_images_before} images")

    cleaned_classes = remove_missing_images(classes, arguments.output_folder)
    write_classes(cleaned_classes, classes_file_path)
    update_class_to_link(cleaned_classes, class_to_link_file_path)

    total_images_after = sum(len(c.image_paths) for c in cleaned_classes)
    logger.info(
        f"Wrote {len(cleaned_classes)} classes with {total_images_after} images "
        f"({len(classes) - len(cleaned_classes)} classes and "
        f"{total_images_before - total_images_after} images removed)"
    )

    log_unreferenced_images(cleaned_classes, arguments.output_folder)
