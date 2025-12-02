import argparse
import json
import math
from io import BytesIO

import numpy as np
import requests
from geopy.geocoders import Nominatim
from PIL import Image, ImageEnhance
from skimage import color, filters, feature, measure, morphology, segmentation
from skimage.filters import threshold_otsu
from scipy import ndimage

# --- Constants ---
TILE_SERVER_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ZOOM_LEVEL = 19  # High zoom level for detailed view
TILE_SIZE = 256  # Standard tile size
EARTH_RADIUS = 6378137  # Earth radius in meters

def geocode_address(address):
    """Converts a US address to latitude and longitude."""
    geolocator = Nominatim(user_agent="property-analyzer-v2")
    try:
        location = geolocator.geocode(address)
        if location:
            return location.latitude, location.longitude
    except Exception as e:
        print(f"Error during geocoding: {e}")
    return None, None

def latlon_to_tile_coords(lat, lon, zoom):
    """Converts latitude and longitude to tile coordinates."""
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    xtile = int((lon + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile

def fetch_satellite_image(lat, lon, zoom, grid_size=3):
    """Fetches a grid of satellite images and stitches them together."""
    center_x, center_y = latlon_to_tile_coords(lat, lon, zoom)
    
    image_grid = []
    for dy in range(-(grid_size//2), grid_size//2 + 1):
        row = []
        for dx in range(-(grid_size//2), grid_size//2 + 1):
            x, y = center_x + dx, center_y + dy
            url = TILE_SERVER_URL.format(x=x, y=y, z=zoom)
            try:
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                tile_image = Image.open(BytesIO(response.content)).convert("RGB")
                row.append(tile_image)
            except requests.exceptions.RequestException as e:
                print(f"Could not download tile {x},{y},{zoom}: {e}")
                return None
        image_grid.append(row)
        
    if not image_grid:
        return None
        
    width = sum(img.width for img in image_grid[0])
    height = sum(row[0].height for row in image_grid)
    
    stitched_image = Image.new('RGB', (width, height))
    
    y_offset = 0
    for row in image_grid:
        x_offset = 0
        for img in row:
            stitched_image.paste(img, (x_offset, y_offset))
            x_offset += img.width
        y_offset += row[0].height
        
    return stitched_image

def enhance_image(pil_image):
    """Enhances the image for better feature detection."""
    # Increase sharpness
    enhancer = ImageEnhance.Sharpness(pil_image)
    sharpened = enhancer.enhance(2.0)
    
    # Increase contrast
    enhancer = ImageEnhance.Contrast(sharpened)
    contrasted = enhancer.enhance(1.3)
    
    return contrasted

def get_map_scale(lat, zoom):
    """Calculates the map scale (meters per pixel) at a given latitude and zoom level."""
    scale = (math.cos(lat * math.pi / 180) * 2 * math.pi * EARTH_RADIUS) / (TILE_SIZE * 2 ** zoom)
    return scale

def detect_buildings(image_array):
    """Detects buildings using multi-method approach."""
    # Convert to different color spaces for analysis
    gray = color.rgb2gray(image_array)
    hsv = color.rgb2hsv(image_array)
    
    # Method 1: Detect non-green areas (buildings are typically not green)
    h, s, v = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    
    # Exclude vegetation (green areas)
    not_vegetation = ~((h > 0.15) & (h < 0.45) & (s > 0.2))
    
    # Method 2: Detect darker areas with structure (roofs)
    # Buildings often have consistent texture and medium-to-low brightness
    darker_areas = v < 0.7
    
    # Method 3: Edge-based detection
    edges = feature.canny(gray, sigma=2)
    dilated_edges = morphology.dilation(edges, morphology.disk(2))
    
    # Combine methods
    building_mask = not_vegetation & darker_areas
    building_mask = morphology.binary_closing(building_mask, morphology.disk(5))
    building_mask = morphology.binary_opening(building_mask, morphology.disk(3))
    
    # Use watershed segmentation to separate connected structures
    distance = ndimage.distance_transform_edt(building_mask)
    local_maxi = feature.peak_local_max(distance, min_distance=20, labels=building_mask)
    markers = np.zeros_like(building_mask, dtype=int)
    markers[tuple(local_maxi.T)] = np.arange(1, len(local_maxi) + 1)
    
    if markers.max() > 0:
        labels = segmentation.watershed(-distance, markers, mask=building_mask)
    else:
        labels = measure.label(building_mask)
    
    # Find the best building region (closest to center, reasonable size)
    regions = measure.regionprops(labels)
    
    if not regions:
        return None
    
    img_center = np.array([image_array.shape[0] / 2, image_array.shape[1] / 2])
    best_region = None
    min_score = float('inf')
    
    for region in regions:
        area = region.area
        if area < 500 or area > 50000:  # Filter unreasonable sizes
            continue
            
        # Check if shape is somewhat rectangular (buildings usually are)
        if region.major_axis_length == 0:
            continue
            
        aspect_ratio = region.minor_axis_length / region.major_axis_length
        if aspect_ratio < 0.15:  # Too thin
            continue
            
        # Calculate score based on centrality and size
        centroid = np.array(region.centroid)
        dist_to_center = np.linalg.norm(img_center - centroid)
        
        # Prefer larger buildings closer to center
        score = dist_to_center / (area ** 0.3)
        
        if score < min_score:
            min_score = score
            best_region = region
    
    return best_region

def detect_gardens(image_array):
    """Detects garden/vegetation areas using green color."""
    hsv = color.rgb2hsv(image_array)
    h, s, v = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    
    # Detect green vegetation
    # Hue: 0.2-0.5 (green range in normalized HSV)
    # Saturation: > 0.15 (not too desaturated)
    # Value: > 0.2 (not too dark)
    green_mask = (h > 0.20) & (h < 0.50) & (s > 0.15) & (v > 0.20)
    
    # Clean up the mask
    green_mask = morphology.remove_small_objects(green_mask, min_size=100)
    green_mask = morphology.binary_closing(green_mask, morphology.disk(3))
    
    return green_mask

def calculate_dimensions_from_region(region, scale):
    """Calculates dimensions from a region."""
    if region is None:
        return 0, 0, 0
    
    length_m = region.major_axis_length * scale
    width_m = region.minor_axis_length * scale
    area_m2 = region.area * (scale ** 2)
    
    # Convert to feet
    length_ft = length_m * 3.28084
    width_ft = width_m * 3.28084
    area_ft2 = area_m2 * 10.7639
    
    return round(length_ft, 2), round(width_ft, 2), round(area_ft2, 2)

def calculate_garden_dimensions(mask, scale):
    """Calculates garden dimensions from binary mask."""
    if not np.any(mask):
        return 0, 0, 0
    
    # Get bounding box of all garden areas
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return 0, 0, 0
    
    height_px = rows.max() - rows.min()
    width_px = cols.max() - cols.min()
    area_px = np.sum(mask)
    
    length_m = max(height_px, width_px) * scale
    width_m = min(height_px, width_px) * scale
    area_m2 = area_px * (scale ** 2)
    
    # Convert to feet
    length_ft = length_m * 3.28084
    width_ft = width_m * 3.28084
    area_ft2 = area_m2 * 10.7639
    
    return round(length_ft, 2), round(width_ft, 2), round(area_ft2, 2)

def crop_home_area(pil_image, building_region, padding=20):
    """Crops the image to show just the home area with some padding."""
    if building_region is None:
        return None
    
    # Get bounding box
    minr, minc, maxr, maxc = building_region.bbox
    
    # Add padding
    img_array = np.array(pil_image)
    height, width = img_array.shape[:2]
    
    minr = max(0, minr - padding)
    minc = max(0, minc - padding)
    maxr = min(height, maxr + padding)
    maxc = min(width, maxc + padding)
    
    # Crop the image
    cropped = pil_image.crop((minc, minr, maxc, maxr))
    
    return cropped

def draw_detections(pil_image, building_region, garden_mask):
    """Draws detections on the image for visualization."""
    img_array = np.array(pil_image)
    
    # Draw building boundary in green
    if building_region is not None:
        coords = building_region.coords
        for i in range(len(coords)):
            y, x = coords[i]
            if 0 <= y < img_array.shape[0] and 0 <= x < img_array.shape[1]:
                img_array[int(y), int(x)] = [0, 255, 0]
    
    # Draw garden areas in red
    if garden_mask is not None:
        garden_coords = np.where(garden_mask)
        for i in range(0, len(garden_coords[0]), 10):  # Sample every 10th pixel
            y, x = garden_coords[0][i], garden_coords[1][i]
            if 0 <= y < img_array.shape[0] and 0 <= x < img_array.shape[1]:
                img_array[y, x] = [255, 0, 0]
    
    return Image.fromarray(img_array)

def analyze_property(location):
    """Main function to analyze a property."""
    
    # Parse location
    is_coords = False
    if ',' in location:
        parts = location.split(',')
        if len(parts) == 2:
            try:
                lat, lon = float(parts[0].strip()), float(parts[1].strip())
                is_coords = True
            except ValueError:
                pass

    if not is_coords:
        lat, lon = geocode_address(location)
        if lat is None:
            print(f"Could not geocode address: {location}")
            return None

    print(f"Analyzing location: Lat={lat}, Lon={lon}")
    
    # Fetch satellite image
    pil_image = fetch_satellite_image(lat, lon, ZOOM_LEVEL)
    if pil_image is None:
        print("Failed to fetch satellite image.")
        return None
    
    # Enhance image
    enhanced_pil = enhance_image(pil_image)
    image_array = np.array(enhanced_pil)
    
    # Get map scale
    scale = get_map_scale(lat, ZOOM_LEVEL)
    
    # Detect buildings
    print("Detecting building boundaries...")
    building_region = detect_buildings(image_array)
    
    # Detect gardens
    print("Detecting garden areas...")
    garden_mask = detect_gardens(image_array)
    
    # Calculate dimensions
    home_length, home_width, home_area = calculate_dimensions_from_region(building_region, scale)
    garden_length, garden_width, garden_area = calculate_garden_dimensions(garden_mask, scale)
    
    # Create visualization
    vis_image = draw_detections(enhanced_pil, building_region, garden_mask)
    output_path = "processed_image.jpg"
    vis_image.save(output_path)
    
    # Crop home area
    cropped_home = None
    cropped_path = None
    if building_region is not None:
        cropped_home = crop_home_area(enhanced_pil, building_region, padding=30)
        if cropped_home is not None:
            cropped_path = "cropped_home.jpg"
            cropped_home.save(cropped_path)
            print(f"Cropped home image saved to: {cropped_path}")
    
    # Prepare results
    results = {
        "home_length": f"{home_length} ft",
        "home_width": f"{home_width} ft",
        "home_area": f"{home_area} sq ft",
        "garden_length": f"{garden_length} ft",
        "garden_width": f"{garden_width} ft",
        "garden_area": f"{garden_area} sq ft",
        "image_used": output_path,
        "cropped_home_image": cropped_path if cropped_path else "N/A"
    }
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze a U.S. property for structural measurements.")
    parser.add_argument("location", type=str, nargs='+', help="Address or 'latitude,longitude' coordinates.")
    args = parser.parse_args()
    
    location_str = " ".join(args.location)
    
    print("="*60)
    print("PROPERTY ANALYSIS SYSTEM v2.0")
    print("="*60)
    
    analysis_results = analyze_property(location_str)
    
    if analysis_results:
        output_json_path = "analysis_results.json"
        with open(output_json_path, 'w') as f:
            json.dump(analysis_results, f, indent=4)
        
        print("\n" + "="*60)
        print("ANALYSIS RESULTS:")
        print("="*60)
        print(json.dumps(analysis_results, indent=2))
        print("\n" + "="*60)
        print(f"Results saved to: {output_json_path}")
        print(f"Visualization saved to: {analysis_results['image_used']}")
        if analysis_results.get('cropped_home_image') and analysis_results['cropped_home_image'] != "N/A":
            print(f"Cropped home image saved to: {analysis_results['cropped_home_image']}")
        print("="*60)
    else:
        print("Analysis failed. Please check the location and try again.")


