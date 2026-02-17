"""
Create sample geometry images for testing.
Uses PIL to generate simple geometric shapes.
"""

import os
import sys

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("PIL not installed. Run: pip install Pillow")
    sys.exit(1)


def create_triangle_image(output_path: str, angles: tuple = (30, 60, 90)):
    """Create a simple triangle image."""
    img = Image.new('RGB', (400, 400), color='white')
    draw = ImageDraw.Draw(img)

    # Draw triangle
    points = [(200, 50), (50, 350), (350, 350)]
    draw.polygon(points, outline='black', width=2)

    # Add angle labels
    draw.text((190, 70), f"A={angles[0]}°", fill='blue')
    draw.text((30, 330), f"B={angles[1]}°", fill='blue')
    draw.text((320, 330), f"C=?", fill='red')

    # Add title
    draw.text((120, 10), "Find angle C", fill='black')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img.save(output_path)
    print(f"Created: {output_path}")


def create_right_triangle_image(output_path: str, a: int = 3, b: int = 4):
    """Create a right triangle with labeled sides."""
    img = Image.new('RGB', (400, 400), color='white')
    draw = ImageDraw.Draw(img)

    # Draw right triangle
    points = [(50, 350), (50, 100), (350, 350)]
    draw.polygon(points, outline='black', width=2)

    # Draw right angle marker
    draw.rectangle([(50, 330), (70, 350)], outline='black')

    # Add side labels
    draw.text((20, 220), f"{a}", fill='blue', anchor="mm")
    draw.text((180, 360), f"{b}", fill='blue')
    draw.text((200, 200), "c=?", fill='red')

    # Add title
    draw.text((100, 10), "Find the hypotenuse", fill='black')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img.save(output_path)
    print(f"Created: {output_path}")


def create_rectangle_image(output_path: str, length: int = 8, width: int = 5):
    """Create a rectangle with labeled dimensions."""
    img = Image.new('RGB', (400, 400), color='white')
    draw = ImageDraw.Draw(img)

    # Draw rectangle
    draw.rectangle([(50, 100), (350, 300)], outline='black', width=2)

    # Add dimension labels
    draw.text((200, 310), f"length = {length}", fill='blue', anchor="mm")
    draw.text((20, 200), f"w={width}", fill='blue')

    # Add title
    draw.text((130, 50), "Find the area", fill='black')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img.save(output_path)
    print(f"Created: {output_path}")


def create_circle_image(output_path: str, radius: int = 7):
    """Create a circle with labeled radius."""
    img = Image.new('RGB', (400, 400), color='white')
    draw = ImageDraw.Draw(img)

    # Draw circle
    center = (200, 200)
    r = 120
    draw.ellipse([(center[0]-r, center[1]-r), (center[0]+r, center[1]+r)],
                 outline='black', width=2)

    # Draw radius line
    draw.line([(center[0], center[1]), (center[0]+r, center[1])], fill='blue', width=2)
    draw.text((center[0]+r//2, center[1]-20), f"r={radius}", fill='blue')

    # Mark center
    draw.ellipse([(center[0]-3, center[1]-3), (center[0]+3, center[1]+3)], fill='black')

    # Add title
    draw.text((100, 30), "Find the circumference", fill='black')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img.save(output_path)
    print(f"Created: {output_path}")


def create_generic_geometry_image(output_path: str):
    """Create a generic geometry problem image."""
    img = Image.new('RGB', (400, 400), color='white')
    draw = ImageDraw.Draw(img)

    # Draw a complex figure
    # Triangle
    draw.polygon([(200, 50), (100, 200), (300, 200)], outline='black', width=2)
    # Square below
    draw.rectangle([(100, 200), (300, 350)], outline='black', width=2)

    # Add labels
    draw.text((190, 30), "x", fill='red')
    draw.text((80, 270), "12", fill='blue')

    # Add title
    draw.text((120, 360), "Find the value of x", fill='black')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img.save(output_path)
    print(f"Created: {output_path}")


def main():
    """Create all sample images."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Create data images directory
    imgs_dir = os.path.join(base_dir, "data", "processed", "imgs")
    os.makedirs(imgs_dir, exist_ok=True)

    # Create sample images for training data
    create_triangle_image(os.path.join(imgs_dir, "sample_001.png"))
    create_right_triangle_image(os.path.join(imgs_dir, "sample_002.png"))
    create_rectangle_image(os.path.join(imgs_dir, "sample_003.png"))
    create_generic_geometry_image(os.path.join(imgs_dir, "sample_004.png"))
    create_circle_image(os.path.join(imgs_dir, "sample_005.png"))

    # Create validation images
    create_triangle_image(os.path.join(imgs_dir, "val_001.png"), (30, 60, 90))
    create_rectangle_image(os.path.join(imgs_dir, "val_002.png"))

    # Create test images
    create_rectangle_image(os.path.join(imgs_dir, "test_001.png"))
    create_triangle_image(os.path.join(imgs_dir, "test_002.png"))
    create_rectangle_image(os.path.join(imgs_dir, "test_003.png"))

    # Create test sample image for inference testing
    tests_dir = os.path.join(base_dir, "tests")
    os.makedirs(tests_dir, exist_ok=True)
    create_right_triangle_image(os.path.join(tests_dir, "sample.jpg"), a=3, b=4)

    print("\nAll sample images created successfully!")
    print(f"Training images: {imgs_dir}")
    print(f"Test image: {os.path.join(tests_dir, 'sample.jpg')}")


if __name__ == "__main__":
    main()
