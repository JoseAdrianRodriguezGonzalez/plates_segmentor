import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


def visualize_annotations(image_path, annotations):
    image = Image.open(image_path).convert("RGB")
    img_width, img_height = image.size
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image)
    for _, annotation in annotations.iterrows():
        x_center = annotation["x_center"] * img_width
        y_center = annotation["y_center"] * img_height
        width = annotation["width"] * img_width
        height = annotation["height"] * img_height
        x_min = x_center - width / 2
        y_min = y_center - height / 2
        rectangle = patches.Rectangle(
            (x_min, y_min),
            width,
            height,
            linewidth=2,
            edgecolor="red",
            facecolor="none",
        )
        ax.add_patch(rectangle)
        ax.text(
            x_min,
            y_min - 5,
            f"LP {annotation['object_id']}",
            color="yellow",
            fontsize=10,
            backgroundcolor="black",
        )

    ax.set_title(
        f"{image_path}\n"
        f"Image size: {img_width}x{img_height} | "
        f"Bounding boxes: {len(annotations)}"
    )

    ax.axis("off")
    plt.tight_layout()
    plt.show()


def inspect_multiple_annotations(annotation_df):
    counts = annotation_df.groupby("image_path").size()
    multiple_images = counts[counts > 1].index
    for image_path in multiple_images:
        annotations = annotation_df[annotation_df["image_path"] == image_path]
        visualize_annotations(image_path, annotations)
