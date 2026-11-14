"""Fit the parcel-edge model and plot the residual pattern."""
import csv
import math
from pathlib import Path


DATA_PATH = Path(__file__).resolve().with_name("potato_fields.csv")
OUTPUT_PATH = Path(__file__).resolve().with_name("residual_vs_hedge.svg")


def solve(matrix, values):
    """Solve a small dense linear system using Gauss-Jordan elimination."""
    augmented = [row[:] + [value] for row, value in zip(matrix, values)]
    size = len(values)
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("The model features are linearly dependent.")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[column])
            ]
    return [augmented[row][-1] for row in range(size)]


def fit_ols(rows, features):
    """Fit OLS with standardized features and return coefficients and residuals."""
    x = [[float(row[name]) for name in features] for row in rows]
    y = [float(row["edge_m"]) for row in rows]
    count = len(rows)
    means = [sum(row[column] for row in x) / count for column in range(len(features))]
    scales = [
        math.sqrt(sum((row[column] - means[column]) ** 2 for row in x) / count)
        for column in range(len(features))
    ]
    if any(scale == 0 for scale in scales):
        raise ValueError("A model feature has no variation.")

    y_mean = sum(y) / count
    standardized = [
        [(row[column] - means[column]) / scales[column] for column in range(len(features))]
        for row in x
    ]
    covariance = [
        [
            sum(row[left] * row[right] for row in standardized)
            for right in range(len(features))
        ]
        for left in range(len(features))
    ]
    covariance_y = [
        sum(row[column] * (target - y_mean) for row, target in zip(standardized, y))
        for column in range(len(features))
    ]
    standardized_coefficients = solve(covariance, covariance_y)
    slopes = [
        coefficient / scale
        for coefficient, scale in zip(standardized_coefficients, scales)
    ]
    intercept = y_mean - sum(
        slope * mean for slope, mean in zip(slopes, means)
    )
    residuals = [
        target - (intercept + sum(slope * value for slope, value in zip(slopes, row)))
        for target, row in zip(y, x)
    ]
    r_squared = 1 - sum(value * value for value in residuals) / sum(
        (value - y_mean) ** 2 for value in y
    )
    return [intercept] + slopes, residuals, r_squared


def gaussian_smooth(grid, sigma=1.0):
    radius = 4
    kernel = [math.exp(-(offset * offset) / (2 * sigma * sigma))
              for offset in range(-radius, radius + 1)]
    total = sum(kernel)
    kernel = [weight / total for weight in kernel]
    height, width = len(grid), len(grid[0])

    horizontal = [[0.0] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            horizontal[y][x] = sum(
                kernel[offset + radius] * grid[y][min(width - 1, max(0, x + offset))]
                for offset in range(-radius, radius + 1)
            )

    smoothed = [[0.0] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            smoothed[y][x] = sum(
                kernel[offset + radius] * horizontal[min(height - 1, max(0, y + offset))][x]
                for offset in range(-radius, radius + 1)
            )
    return smoothed


def svg_text(x, y, text, size=13, anchor="middle", rotate=None):
    transform = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate is not None else ""
    return (
        f'<text x="{x:.2f}" y="{y:.2f}"{transform} font-size="{size}" '
        f'text-anchor="{anchor}" font-family="sans-serif">{text}</text>'
    )


def make_figure(rows, residuals):
    width, height = 1100, 760
    left, plot_width = 100, 940
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(width / 2, 28, "Residual after perimeter + ditch model vs measured hedge length", 18),
    ]

    hedge = [float(row["hedge_m"]) for row in rows]
    x_min, x_max = min(hedge), max(hedge)
    y_min, y_max = min(residuals), max(residuals)
    x_pad = max((x_max - x_min) * 0.02, 0.1)
    y_pad = max((y_max - y_min) * 0.04, 0.1)
    x_min, x_max = x_min - x_pad, x_max + x_pad
    y_min, y_max = y_min - y_pad, y_max + y_pad
    top, plot_height = 55, 235
    parts.append(f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" '
                 'fill="none" stroke="#333"/>')
    for x_value in range(math.ceil(x_min / 10) * 10, math.floor(x_max / 10) * 10 + 1, 10):
        x_pos = left + (x_value - x_min) / (x_max - x_min) * plot_width
        parts.append(f'<line x1="{x_pos:.2f}" y1="{top}" x2="{x_pos:.2f}" '
                     f'y2="{top + plot_height}" stroke="#ddd"/>')
        parts.append(svg_text(x_pos, top + plot_height + 18, str(x_value), 11))
    for y_value in (-2, -1, 0, 1, 2):
        if not y_min <= y_value <= y_max:
            continue
        y_pos = top + plot_height - (y_value - y_min) / (y_max - y_min) * plot_height
        parts.append(f'<line x1="{left}" y1="{y_pos:.2f}" x2="{left + plot_width}" '
                     f'y2="{y_pos:.2f}" stroke="#ddd"/>')
        parts.append(svg_text(left - 10, y_pos + 4, str(y_value), 11, "end"))
    for x_value, y_value in zip(hedge, residuals):
        cx = left + (x_value - x_min) / (x_max - x_min) * plot_width
        cy = top + plot_height - (y_value - y_min) / (y_max - y_min) * plot_height
        parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="1.5" fill="#111"/>')
    parts.extend([
        svg_text(left + plot_width / 2, top + plot_height + 40, "hedge_m (Mariette)"),
        svg_text(25, top + plot_height / 2, "diagnostic residual (m)", 12, rotate=-90),
        svg_text(width / 2, 330, "Smoothed density for residuals between -1.2 m and 1.2 m", 16),
    ])

    x_start, x_step, x_bins = 9.0, 0.25, 160
    y_start, y_step, y_bins = -1.3, 0.06, 43
    histogram = [[0.0] * x_bins for _ in range(y_bins)]
    included = 0
    for row, residual in zip(rows, residuals):
        hedge_value = float(row["hedge_m"])
        if abs(residual) >= 1.2 or not x_start <= hedge_value < x_start + x_bins * x_step:
            continue
        x_bin = int((hedge_value - x_start) / x_step)
        y_bin = int((residual - y_start) / y_step)
        if 0 <= x_bin < x_bins and 0 <= y_bin < y_bins:
            histogram[y_bin][x_bin] += 1
            included += 1
    density = gaussian_smooth(histogram)
    maximum = max(max(row) for row in density) or 1.0
    heat_top, heat_height = 385, 275
    cell_width, cell_height = plot_width / x_bins, heat_height / y_bins
    parts.append(f'<rect x="{left}" y="{heat_top}" width="{plot_width}" height="{heat_height}" '
                 'fill="white" stroke="#333"/>')
    for y_bin, row in enumerate(density):
        for x_bin, value in enumerate(row):
            if value <= 0.02:
                continue
            shade = round(255 * (1 - value / maximum))
            color = f"#{shade:02x}{shade:02x}{shade:02x}"
            x_pos = left + x_bin * cell_width
            y_pos = heat_top + heat_height - (y_bin + 1) * cell_height
            parts.append(f'<rect x="{x_pos:.2f}" y="{y_pos:.2f}" width="{cell_width + 0.2:.2f}" '
                         f'height="{cell_height + 0.2:.2f}" fill="{color}"/>')
    parts.append(f'<rect x="{left}" y="{heat_top}" width="{plot_width}" height="{heat_height}" '
                 'fill="none" stroke="#333"/>')
    for x_value in range(10, 50, 5):
        x_pos = left + (x_value - x_start) / (x_bins * x_step) * plot_width
        parts.append(f'<line x1="{x_pos:.2f}" y1="{heat_top + heat_height}" '
                     f'x2="{x_pos:.2f}" y2="{heat_top + heat_height + 5}" stroke="#333"/>')
        parts.append(svg_text(x_pos, heat_top + heat_height + 20, str(x_value), 11))
    for y_value in (-1.2, -0.6, 0, 0.6, 1.2):
        y_pos = heat_top + heat_height - (y_value - y_start) / (y_bins * y_step) * heat_height
        parts.append(svg_text(left - 10, y_pos + 4, f"{y_value:g}", 11, "end"))
    parts.extend([
        svg_text(left + plot_width / 2, heat_top + heat_height + 42,
                 "hedge_m (Mariette)"),
        svg_text(25, heat_top + heat_height / 2, "diagnostic residual (m)", 12, rotate=-90),
        svg_text(width / 2, 744, f"{included} fields in density plot", 12),
        "</svg>",
    ])
    OUTPUT_PATH.write_text("\n".join(parts), encoding="utf-8")


def main():
    with DATA_PATH.open(encoding="utf-8-sig", newline="") as data_file:
        rows = list(csv.DictReader(data_file))
    if not rows:
        raise ValueError(f"No data rows found in {DATA_PATH}.")

    for row in rows:
        long_side = float(row["long_side_m"])
        area = float(row["area_ha"])
        row["perim"] = str(2 * (long_side + area * 10_000 / long_side))

    _, _, declared_r2 = fit_ols(rows, ["area_ha", "long_side_m"])
    diagnostic_coefficients, residuals, diagnostic_r2 = fit_ols(
        rows, ["perim", "ditch_m"]
    )
    print(f"Declared-dimensions model R2 = {declared_r2:.6f}")
    print(
        "Diagnostic model (uses Mariette's ditch measurement): "
        f"coefficients = {[round(value, 6) for value in diagnostic_coefficients]}, "
        f"R2 = {diagnostic_r2:.8f}"
    )
    make_figure(rows, residuals)
    print(f"Saved residual plot to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
