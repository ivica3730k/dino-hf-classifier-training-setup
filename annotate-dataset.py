import argparse
import csv
from dataclasses import dataclass
import difflib
import logging
import os
import shutil
import time
import tkinter as tk

from PIL import Image, ImageTk

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(module)s:%(lineno)d - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logging.getLogger("PIL").setLevel(logging.WARNING)

MAX_IMAGE_SIZE = (900, 600)
MAX_SUGGESTIONS = 8
ANNOTATED_COLUMNS = ["class_id", "class_name", "image"]
CLASSES_COLUMNS = ["num", "search_term", "title", "image_paths"]


@dataclass
class ArgParseArguments:
    output_folder: str


def parse_arguments() -> ArgParseArguments:
    # defaults values if not provided:
    # output_folder: "dataset"
    parser = argparse.ArgumentParser(
        description="Give every dataset image a class name; writes annotated-classes.txt (one image per row)."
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


@dataclass
class ImageItem:
    title: str  # scraped product title, shown as a hint
    image_path: str  # file name, relative to the dataset folder


@dataclass
class ClassRow:
    num: str
    search_term: str
    title: str
    image_paths: list[str]


def read_classes(classes_file_path: str) -> list[ClassRow]:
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


def remove_missing_images(
    classes: list[ClassRow], output_folder: str
) -> list[ClassRow]:
    cleaned_classes = []
    for class_row in classes:
        existing_paths = [
            p
            for p in class_row.image_paths
            if os.path.isfile(os.path.join(output_folder, p))
        ]
        removed = len(class_row.image_paths) - len(existing_paths)
        if removed:
            logger.debug(
                f"'{class_row.title}': {removed} image(s) deleted, {len(existing_paths)} left"
            )
        if not existing_paths:
            logger.info(f"Dropping class '{class_row.title}': no images left")
            continue
        cleaned_classes.append(
            ClassRow(
                class_row.num, class_row.search_term, class_row.title, existing_paths
            )
        )
    return cleaned_classes


def write_csv(file_path: str, columns: list[str], rows: list[list]) -> None:
    temp_file_path = f"{file_path}.tmp"
    with open(temp_file_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)
    os.replace(temp_file_path, file_path)


def write_classes(classes: list[ClassRow], classes_file_path: str) -> None:
    write_csv(
        classes_file_path,
        CLASSES_COLUMNS,
        [
            [
                class_num,
                class_row.search_term,
                class_row.title,
                "|".join(class_row.image_paths),
            ]
            for class_num, class_row in enumerate(classes)
        ],
    )


def update_class_to_link(classes: list[ClassRow], class_to_link_file_path: str) -> None:
    if not os.path.isfile(class_to_link_file_path):
        return
    with open(class_to_link_file_path, "r", encoding="utf-8", newline="") as file:
        links_by_old_num = {row["num"]: row["link"] for row in csv.DictReader(file)}
    new_num_by_old_num = {
        class_row.num: class_num for class_num, class_row in enumerate(classes)
    }
    rows = [
        [new_num_by_old_num[old_num], link]
        for old_num, link in links_by_old_num.items()
        if old_num in new_num_by_old_num
    ]
    write_csv(class_to_link_file_path, ["num", "link"], sorted(rows))


class AnnotationStore:
    # annotated-classes.txt: one row per image (image -> class name). Every change rewrites the file straight
    # away, so quitting at any point loses nothing. Class ids are given in order of first use in the file,
    # so they stay 0..n-1 without gaps when a class loses its last image.

    def __init__(self, file_path: str):
        self.file_path = file_path
        self.classes_by_image: dict[str, str] = (
            {}
        )  # file order; editing an image keeps its row in place
        self.history: list[tuple[str, str | None]] = (
            []
        )  # (image, class before the change) for undo
        if os.path.isfile(file_path) and os.path.getsize(file_path) > 0:
            with open(file_path, "r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self.classes_by_image[row["image"]] = row["class_name"]

    @property
    def class_ids(self) -> dict[str, int]:
        # class name -> id, in the order classes first appear
        ids: dict[str, int] = {}
        for class_name in self.classes_by_image.values():
            ids.setdefault(class_name, len(ids))
        return ids

    @property
    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for class_name in self.classes_by_image.values():
            counts[class_name] = counts.get(class_name, 0) + 1
        return counts

    def get(self, image: str) -> str | None:
        return self.classes_by_image.get(image)

    def find_class(self, name: str) -> str | None:
        # existing class with this name, ignoring case and surrounding spaces
        wanted = name.strip().lower()
        return next(
            (existing for existing in self.class_ids if existing.lower() == wanted),
            None,
        )

    def set(self, image: str, class_name: str) -> None:
        class_name = self.find_class(class_name) or class_name.strip()
        previous = self.classes_by_image.get(image)
        if previous == class_name:
            return
        self.history.append((image, previous))
        self.classes_by_image[image] = class_name
        self.save()
        logger.info(
            f"{image} -> {class_name}" + (f" (was {previous})" if previous else "")
        )

    def remove(self, image: str) -> None:
        # image deleted from the dataset: drop its row too (not undoable, like the deletion itself)
        if self.classes_by_image.pop(image, None) is not None:
            self.history = [(i, c) for i, c in self.history if i != image]
            self.save()

    def undo(self) -> str | None:
        # puts back the class an image had before the last change; returns that image
        if not self.history:
            return None
        image, previous = self.history.pop()
        if previous is None:
            del self.classes_by_image[image]
        else:
            self.classes_by_image[image] = previous
        self.save()
        logger.info(
            f"Undid change to {image}"
            + (f", back to {previous}" if previous else ", not annotated")
        )
        return image

    def save(self) -> None:
        # rewrite through a temp file, so a crash never leaves a half-written file
        class_ids = self.class_ids
        temp_file_path = f"{self.file_path}.tmp"
        with open(temp_file_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(ANNOTATED_COLUMNS)
            for image, class_name in self.classes_by_image.items():
                writer.writerow([class_ids[class_name], class_name, image])
        os.replace(temp_file_path, self.file_path)

    def class_for_title(
        self, title: str, images_by_title: dict[str, list[str]], exclude: str
    ) -> str | None:
        # class given to another image of the same product
        for image in images_by_title.get(title, []):
            if image != exclude and image in self.classes_by_image:
                return self.classes_by_image[image]
        return None


def rank_classes(
    query: str, class_counts: dict[str, int], title: str, preferred: list[str]
) -> list[str]:
    # search-engine style suggestions for what was typed so far
    query = query.strip().lower()

    if not query:
        # nothing typed: the preferred classes first (in order), then classes that look like the product title
        title = title.lower()
        others = sorted(
            (name for name in class_counts if name not in preferred),
            key=lambda name: (
                -difflib.SequenceMatcher(None, name.lower(), title).ratio(),
                name.lower(),
            ),
        )
        return list(preferred) + others

    query_words = query.split()
    scored = []
    for name in class_counts:
        lowered = name.lower()
        words = lowered.split()
        if lowered == query:
            score = 0
        elif lowered.startswith(query):
            score = 1
        elif any(word.startswith(query) for word in words):
            score = 2
        elif query in lowered:
            score = 3
        elif all(any(word.startswith(q) for word in words) for q in query_words):
            score = 4  # every typed word starts some word of the name, in any order
        elif difflib.SequenceMatcher(None, lowered, query).ratio() >= 0.6:
            score = 5  # close enough to catch typos
        else:
            continue
        # better match first, then the classes used most, then alphabetical
        scored.append((score, -class_counts[name], lowered, name))
    return [name for *_, name in sorted(scored)]


def delete_image(output_folder: str, image_path: str) -> None:
    # moved to deleted/ rather than deleted, so a wrong key press can be undone by moving it back
    # (re-add it to classes.txt by hand in that case)
    deleted_folder = os.path.join(output_folder, "deleted")
    os.makedirs(deleted_folder, exist_ok=True)
    shutil.move(
        os.path.join(output_folder, image_path),
        os.path.join(deleted_folder, image_path),
    )

    # regenerate classes.txt and class-to-link.txt straight away (a product with no images left is dropped),
    # so quitting at any point leaves them correct
    classes_file_path = os.path.join(output_folder, "classes.txt")
    cleaned_classes = remove_missing_images(
        read_classes(classes_file_path), output_folder
    )
    write_classes(cleaned_classes, classes_file_path)
    update_class_to_link(
        cleaned_classes, os.path.join(output_folder, "class-to-link.txt")
    )
    logger.info(f"Deleted {image_path}")


class Annotator:
    def __init__(
        self,
        root: tk.Tk,
        output_folder: str,
        items: list[ImageItem],
        store: AnnotationStore,
    ):
        self.root = root
        self.output_folder = output_folder
        self.store = store
        self.items = items  # every image; annotated ones can be revisited with Left
        self.images_by_title: dict[str, list[str]] = {}
        for item in items:
            self.images_by_title.setdefault(item.title, []).append(item.image_path)
        # open on the first image that isn't annotated yet
        self.index = next(
            (i for i, item in enumerate(items) if store.get(item.image_path) is None),
            len(items) - 1,
        )
        self.index = max(self.index, 0)
        self.deleted = 0
        # class given most recently: what Enter uses when nothing is typed (starts from the file's last row)
        self.last_class_name: str | None = next(
            reversed(store.classes_by_image.values()), None
        )
        self.suggestions: list[str] = []
        self.highlight = -1  # -1: nothing highlighted, Enter uses what is typed
        self.last_delete_key_time = 0.0
        self.photo = None  # keep a reference, Tk drops images that are only referenced from the label

        # left pane: every class so far
        left = tk.Frame(root)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0), pady=10)
        tk.Label(left, text="Classes", font=("Helvetica", 14, "bold")).pack(anchor="w")
        self.class_list = tk.Listbox(
            left, width=34, font=("Menlo", 12), activestyle="none", takefocus=0
        )
        self.class_list.pack(fill=tk.Y, expand=True)
        self.class_list.bind("<Double-Button-1>", lambda _: self.pick_from_class_list())

        # right pane: product title, image, then the entry with suggestions at the bottom
        right = tk.Frame(root)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.title_label = tk.Label(
            right, font=("Helvetica", 16, "bold"), wraplength=MAX_IMAGE_SIZE[0]
        )
        self.title_label.pack()
        self.info_label = tk.Label(right, font=("Helvetica", 11), fg="#666")
        self.info_label.pack()
        self.current_class_label = tk.Label(right, font=("Helvetica", 13, "bold"))
        self.current_class_label.pack()
        self.image_label = tk.Label(right)
        self.image_label.pack(expand=True)

        self.entry_text = tk.StringVar()
        self.entry = tk.Entry(
            right, textvariable=self.entry_text, font=("Helvetica", 18)
        )
        self.entry.pack(fill=tk.X, pady=(10, 0))
        self.suggestion_list = tk.Listbox(
            right,
            height=MAX_SUGGESTIONS,
            font=("Helvetica", 14),
            activestyle="none",
            takefocus=0,
        )
        self.suggestion_list.pack(fill=tk.X)
        self.suggestion_list.bind("<Button-1>", lambda e: self.click_suggestion(e))
        self.status_label = tk.Label(right, font=("Helvetica", 12), anchor="w")
        self.status_label.pack(fill=tk.X)
        tk.Label(
            right,
            text="←/→ previous/next image   ↑/↓ choose suggestion   Tab complete   Enter save + next (empty: last class)   "
            "Delete (empty box) delete image   Ctrl+Z undo   Esc quit",
            font=("Helvetica", 11),
            fg="#666",
        ).pack(fill=tk.X)

        self.entry_text.trace_add("write", lambda *_: self.on_type())
        self.entry.bind("<Down>", lambda _: self.move_highlight(1))
        self.entry.bind("<Up>", lambda _: self.move_highlight(-1))
        # Left/Right always change image (they don't move the text cursor; Backspace still edits)
        self.entry.bind("<Left>", lambda _: self.go(-1))
        self.entry.bind("<Right>", lambda _: self.go(1))
        self.entry.bind("<Tab>", lambda _: self.complete())
        self.entry.bind("<Return>", lambda _: self.submit())
        root.bind("<Escape>", lambda _: self.root.destroy())
        root.bind("<Control-z>", lambda _: self.undo())
        root.bind("<Command-z>", lambda _: self.undo())
        # Delete deletes the image when the box is empty; with text in it, it edits the text as usual.
        # On a Mac keyboard the "delete" key is BackSpace, fn+delete is Delete.
        self.entry.bind("<BackSpace>", self.on_delete_key)
        self.entry.bind("<Delete>", self.on_delete_key)

        self.refresh_class_list()
        self.show()

    # ---- display ----

    def refresh_class_list(self) -> None:
        counts = self.store.class_counts
        self.class_list.delete(0, tk.END)
        for name, class_id in sorted(
            self.store.class_ids.items(), key=lambda kv: kv[1]
        ):
            self.class_list.insert(tk.END, f"{class_id:>3}  {name} ({counts[name]})")

    def show(self) -> None:
        if not self.items:
            logger.info("No images left")
            self.root.destroy()
            return

        item = self.current_item()
        image = Image.open(os.path.join(self.output_folder, item.image_path))
        image.thumbnail(MAX_IMAGE_SIZE)
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.config(image=self.photo)
        self.title_label.config(text=item.title)

        annotated = sum(
            1 for i in self.items if self.store.get(i.image_path) is not None
        )
        self.root.title(
            f"Annotate - image {self.index + 1} of {len(self.items)}, {annotated} annotated"
        )
        self.info_label.config(text=item.image_path)
        current = self.store.get(item.image_path)
        if current:
            self.current_class_label.config(
                text=f"Annotated: {self.store.class_ids[current]} '{current}'",
                fg="#1a7f37",
            )
        else:
            self.current_class_label.config(text="Not annotated", fg="#c05000")

        self.entry_text.set("")  # triggers on_type, which fills the suggestions
        self.entry.focus_set()

    def current_item(self) -> ImageItem:
        return self.items[self.index]

    def on_type(self) -> None:
        if not self.items:
            return
        item = self.current_item()
        typed = self.entry_text.get()
        # nothing typed: Enter uses the image's own class if it already has one (so revisiting keeps it),
        # otherwise the last class given. The class of another image of the same product comes next in the list.
        first_choice = self.store.get(item.image_path) or self.last_class_name
        same_product_class = self.store.class_for_title(
            item.title, self.images_by_title, item.image_path
        )
        preferred = [
            name for name in dict.fromkeys([first_choice, same_product_class]) if name
        ]
        self.suggestions = rank_classes(
            typed, self.store.class_counts, item.title, preferred
        )[:MAX_SUGGESTIONS]
        # preselected, so it's one Enter; while typing, Enter uses the typed text
        self.highlight = 0 if (not typed.strip() and preferred) else -1
        self.redraw_suggestions()

    def redraw_suggestions(self) -> None:
        self.suggestion_list.delete(0, tk.END)
        counts = self.store.class_counts
        for name in self.suggestions:
            self.suggestion_list.insert(tk.END, f"{name}  ({counts.get(name, 0)})")
        if self.highlight >= 0:
            self.suggestion_list.selection_set(self.highlight)
            self.suggestion_list.see(self.highlight)
        text = self.describe_enter()
        # new classes in orange so a typo stands out before Enter
        self.status_label.config(
            text=text, fg="#c05000" if "NEW class" in text else "#1a7f37"
        )

    def describe_enter(self) -> str:
        # what Enter will do right now, so a typo never silently becomes a new class
        name = self.chosen_name()
        if not name:
            return "Enter: next image, no change"
        existing = self.store.find_class(name)
        if existing:
            return (
                f"Enter: existing class {self.store.class_ids[existing]} '{existing}'"
            )
        return f"Enter: NEW class '{name.strip()}'"

    def chosen_name(self) -> str:
        if self.highlight >= 0:
            return self.suggestions[self.highlight]
        return self.entry_text.get().strip()

    # ---- keys ----

    def go(self, step: int) -> str:
        new_index = max(0, min(len(self.items) - 1, self.index + step))
        if new_index != self.index:
            self.index = new_index
            self.show()
        return "break"

    def move_highlight(self, step: int) -> str:
        if self.suggestions:
            # -1 (back to what is typed) .. last suggestion
            self.highlight = max(
                -1, min(len(self.suggestions) - 1, self.highlight + step)
            )
            self.suggestion_list.selection_clear(0, tk.END)
            self.redraw_suggestions()
        return "break"  # keep the cursor where it is in the entry

    def complete(self) -> str:
        if self.highlight >= 0:
            name = self.suggestions[self.highlight]
        elif self.suggestions:
            name = self.suggestions[0]
        else:
            return "break"
        self.entry_text.set(name)
        self.entry.icursor(tk.END)
        return "break"  # don't move focus out of the entry

    def click_suggestion(self, event) -> str:
        index = self.suggestion_list.nearest(event.y)
        if 0 <= index < len(self.suggestions):
            self.highlight = index
            self.submit()
        return "break"

    def pick_from_class_list(self) -> None:
        selection = self.class_list.curselection()
        if not selection:
            return
        class_id = int(self.class_list.get(selection[0]).split()[0])
        name = next(n for n, i in self.store.class_ids.items() if i == class_id)
        self.highlight = -1
        self.entry_text.set(name)
        self.submit()

    def submit(self) -> str:
        name = self.chosen_name()
        if name:
            self.store.set(self.current_item().image_path, name)
            self.last_class_name = self.store.get(
                self.current_item().image_path
            )  # stored spelling of the class
            self.refresh_class_list()
        if self.index < len(self.items) - 1:
            self.index += 1
        else:
            logger.info("Last image")
        self.show()
        return "break"

    def on_delete_key(self, _event) -> str | None:
        now = time.monotonic()
        is_repeat = now - self.last_delete_key_time < 0.6
        self.last_delete_key_time = now
        if self.entry_text.get():
            return None  # text in the box: normal editing
        if is_repeat:
            # key held down (or pressed again straight away) after clearing the text: don't let the
            # auto-repeat run on into deleting images
            return "break"
        return self.delete_current()

    def delete_current(self) -> str:
        if not self.items:
            return "break"
        item = self.items.pop(self.index)
        delete_image(self.output_folder, item.image_path)
        self.store.remove(item.image_path)
        self.deleted += 1
        self.index = min(
            self.index, len(self.items) - 1
        )  # same index is now the next image
        self.refresh_class_list()
        self.show()
        return "break"

    def undo(self) -> None:
        image = self.store.undo()
        if image is None:
            return
        # jump to the image whose change was undone
        self.index = next(
            (i for i, item in enumerate(self.items) if item.image_path == image),
            self.index,
        )
        self.refresh_class_list()
        self.show()


if __name__ == "__main__":
    arguments: ArgParseArguments = parse_arguments()
    logger.debug(f"Output folder: {arguments.output_folder}")

    image_items = [
        ImageItem(class_row.title, image_path)
        for class_row in read_classes(
            os.path.join(arguments.output_folder, "classes.txt")
        )
        for image_path in class_row.image_paths
    ]
    annotation_store = AnnotationStore(
        os.path.join(arguments.output_folder, "annotated-classes.txt")
    )
    logger.info(
        f"{len(image_items)} images, {len(annotation_store.classes_by_image)} already annotated, "
        f"{len(annotation_store.class_ids)} classes so far"
    )

    tk_root = tk.Tk()
    tk_root.geometry("1300x900")
    Annotator(tk_root, arguments.output_folder, image_items, annotation_store)
    # bring the window to the front so key presses go to it straight away
    tk_root.lift()
    tk_root.attributes("-topmost", True)
    tk_root.after(200, lambda: tk_root.attributes("-topmost", False))
    tk_root.focus_force()
    tk_root.mainloop()
