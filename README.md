# Property Analysis System v2.0

A Python-based tool that analyzes U.S. properties using satellite imagery to automatically detect and measure buildings and garden areas.

## Features

- **Automated Building Detection**: Uses computer vision techniques to identify building structures from satellite imagery
- **Garden/Vegetation Analysis**: Detects and measures green spaces and garden areas
- **Accurate Measurements**: Calculates dimensions in feet and square footage
- **Address Support**: Geocodes U.S. addresses or accepts latitude/longitude coordinates
- **Visual Output**: Generates annotated images showing detected buildings and gardens
- **Cropped Views**: Creates focused views of the detected property

## How It Works

The system uses a multi-method approach combining:
- **Color Space Analysis**: Converts images to HSV to distinguish vegetation from structures
- **Edge Detection**: Uses Canny edge detection to identify building boundaries
- **Watershed Segmentation**: Separates connected structures for accurate measurement
- **Morphological Operations**: Cleans up detected regions for better accuracy

## Installation

1. Clone or download this repository

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Requirements

- Python 3.7+
- requests
- numpy
- geopy
- Pillow
- python-dotenv
- scikit-image

## Usage

### Command Line Interface

Run the analyzer with an address:
```bash
python property_analyzer_v2.py 123 Main Street, New York, NY
```

Or with coordinates:
```bash
python property_analyzer_v2.py 40.7128,-74.0060
```

### Output Files

The analysis generates three files:

1. **analysis_results.json** - JSON file containing:
   - Home length, width, and area (in feet/sq ft)
   - Garden length, width, and area (in feet/sq ft)
   - References to generated images

2. **processed_image.jpg** - Full satellite view with annotations:
   - Building boundaries marked in green
   - Garden areas marked in red

3. **cropped_home.jpg** - Zoomed-in view of the detected property

### Example Output

```json
{
    "home_length": "110.48 ft",
    "home_width": "79.11 ft",
    "home_area": "5866.73 sq ft",
    "garden_length": "690.29 ft",
    "garden_width": "690.29 ft",
    "garden_area": "91878.29 sq ft",
    "image_used": "processed_image.jpg",
    "cropped_home_image": "cropped_home.jpg"
}
```

## Configuration

The system uses the following default settings (configurable in the code):

- **ZOOM_LEVEL**: 19 (high-resolution satellite imagery)
- **TILE_SIZE**: 256 pixels (standard map tile size)
- **Satellite Source**: ArcGIS World Imagery

## Technical Details

### Image Processing Pipeline

1. **Image Acquisition**: Fetches satellite tiles from ArcGIS and stitches them together
2. **Enhancement**: Increases sharpness and contrast for better feature detection
3. **Building Detection**:
   - Filters out vegetation using HSV color space
   - Identifies darker areas with consistent texture (roofs)
   - Applies edge detection and morphological operations
   - Uses watershed segmentation to separate structures
4. **Garden Detection**:
   - Identifies green areas using HSV hue range (0.2-0.5)
   - Filters by saturation and brightness
   - Removes small noise artifacts
5. **Measurement**: Converts pixel measurements to real-world dimensions using map scale

### Accuracy Considerations

- Best results with clear satellite imagery
- May struggle with properties under heavy tree cover
- Accuracy depends on satellite image resolution and quality
- Designed primarily for residential properties

## Limitations

- Requires internet connection for satellite imagery
- May not work well for properties with complex roof structures
- Garden detection may include trees and surrounding vegetation
- Measurement accuracy depends on satellite image quality and zoom level

## Project Files

- `property_analyzer_v2.py` - Main analysis script with enhanced detection algorithms
- `property_analyzer.py` - Original version (legacy)
- `requirements.txt` - Python package dependencies
- `analysis_results.json` - Most recent analysis output
- `processed_image.jpg` - Annotated satellite imagery
- `cropped_home.jpg` - Cropped view of detected property

## License

This project is provided as-is for educational and research purposes.

## Contributing

Feel free to fork, modify, and improve the detection algorithms. Key areas for enhancement:
- Multi-building detection
- Improved roof type recognition
- Pool and driveway detection
- Property boundary identification

## Troubleshooting

**Issue**: "Could not geocode address"
- **Solution**: Verify the address format is correct and includes city, state

**Issue**: "Failed to fetch satellite image"
- **Solution**: Check internet connection and verify coordinates are valid

**Issue**: Poor detection accuracy
- **Solution**: Try adjusting the ZOOM_LEVEL or using exact coordinates instead of addresses

---

*Built with Python, NumPy, scikit-image, and ArcGIS satellite imagery*

