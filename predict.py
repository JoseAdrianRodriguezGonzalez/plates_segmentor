import os
import argparse

from src.model.swin.inference import (
    load_models,
    predict_image,
    draw_predictions,
)


def main():
    parser = argparse.ArgumentParser(
        description="License Plate Detection and Recognition"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Local path to the input image",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="outputs/predictions/result.jpg",
        help="Output image path",
    )

    parser.add_argument(
        "--cars-threshold",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--lps-threshold",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device: cuda or cpu",
    )

    args = parser.parse_args()

    # Load trained models.
    cars_model, lps_model, device = load_models(device=args.device)

    print(f"\nInference device: {device}")
    print(f"Input image: {args.image}")

    # Run the complete pipeline.
    image, predictions = predict_image(
        image_path=args.image,
        cars_model=cars_model,
        lps_model=lps_model,
        device=device,
        cars_threshold=args.cars_threshold,
        lps_threshold=args.lps_threshold,
    )

    # Draw predictions.
    output_image = draw_predictions(
        image=image,
        predictions=predictions,
    )

    # Create output directory.
    output_directory = os.path.dirname(args.output)

    if output_directory:
        os.makedirs(output_directory, exist_ok=True)

    # Save annotated image.
    output_image.save(args.output)

    print("\n" + "=" * 45)
    print("INFERENCE RESULTS")
    print("=" * 45)

    if not predictions:
        print("No license plates detected.")

    for prediction in predictions:
        print(
            f"Plate {prediction['plate_index'] + 1}: "
            f"{prediction['text'] or 'Characters not recognized'}"
        )
        print(f"Detection confidence: {prediction['score']:.4f}")
        print(f"Characters detected: {len(prediction['characters'])}")

    print("=" * 45)
    print(f"Annotated image saved at: {args.output}")

    # Display result using the system image viewer.
    output_image.show()


if __name__ == "__main__":
    main()
