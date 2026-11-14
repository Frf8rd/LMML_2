
"""
IDEA
  Observers do not make random mistakes when reading rings: their errors depend on
  the TYPE OF TERRAIN around the observation location (radius ~1 km: trees, cropland,
  buildings, water, other).
  For birds in the register, the true code is known -> we learn how letters are
  misread in each terrain type. Then we decode the ring of a stork that is not
  in the register.

STEPS
  1. Match each ring reading to a bird in the register (same species, lives nearby).
  2. Find groups of similar-looking letters (a letter can only be confused with
     letters from its own group).
  3. For each location, calculate the proportions of terrain types
     (ESA WorldCover, 1 km radius).
  4. Learn confusion matrices: "true letter -> observed letter" for each terrain type.
  5. Find the location where the unregistered stork was observed and select the
     most likely true letter at each position.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- constants
TERRAIN_TYPES = ["trees", "crop", "built", "water", "other"]

# ESA WorldCover codes -> our terrain types.
# Anything not in the dictionary is classified as "other".
WORLDCOVER_CODE_TO_TERRAIN = {10: "trees", 40: "crop", 50: "built", 80: "water", 90: "water"}

WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
)

LETTERS_PER_GROUP = 4          # Each group contains 4 similar-looking letters
MAX_DIST_TO_REGISTERED_BIRD_KM = 0.5   # A registered bird is considered to live within 0.5 km of an observation
RING_LENGTH = 6


# --------------------------------------------------------------------------- utilities
def distance_km(lat1, lon1, lat2, lon2):
    """Distance on a sphere (haversine formula). lat2/lon2 can be arrays."""
    to_rad = np.pi / 180
    a = (np.sin((lat2 - lat1) * to_rad / 2) ** 2
         + np.cos(lat1 * to_rad) * np.cos(lat2 * to_rad) * np.sin((lon2 - lon1) * to_rad / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))   # 12742 = 2 * Earth's radius in km


def count_mismatches(ring_read: str, true_ring: str) -> int:
    """Count how many observed letters (excluding '?') do not match the true code."""
    return sum(1 for read, true in zip(ring_read, true_ring) if read != "?" and read != true)


# --------------------------------------------------------------------------- step 1
def match_readings_to_registered_birds(observations, register):
    """
    For each ring reading, find a bird in the register of the same species
    located within 0.5 km.
    If there are several candidates, choose the one whose code differs the
    least from the observed reading.
    Result: a table of readings with a true_ring column (None if no bird is found).
    """
    readings = observations[observations.ring_read.notna()].copy()
    matched_rings = []
    for _, reading in readings.iterrows():
        same_species = register[register.species == reading.species]
        distances = distance_km(reading.latitude, reading.longitude,
                                same_species.ringed_latitude.values,
                                same_species.ringed_longitude.values)
        nearby = same_species[distances < MAX_DIST_TO_REGISTERED_BIRD_KM]
        if len(nearby) == 0:
            matched_rings.append(None)
        else:
            best = min(nearby.ring, key=lambda ring: count_mismatches(reading.ring_read, ring))
            matched_rings.append(best)
    readings["true_ring"] = matched_rings
    return readings


# --------------------------------------------------------------------------- step 2
def find_letter_groups(known_readings):
    """
    If a true letter A has been read as B at least 3 times, we consider A and B
    to be "connected".
    Connected letters are merged into groups using union-find.
    We expect 6 groups containing 4 letters each.
    """
    confusion_counts = {}   # (true letter, observed letter) -> number of occurrences
    for true_ring, ring_read in zip(known_readings.true_ring, known_readings.ring_read):
        for true_letter, read_letter in zip(true_ring, ring_read):
            if read_letter != "?" and read_letter != true_letter:
                key = (true_letter, read_letter)
                confusion_counts[key] = confusion_counts.get(key, 0) + 1

    all_letters = sorted(set("".join(known_readings.true_ring)))
    parent = {letter: letter for letter in all_letters}

    def find_root(letter):
        while parent[letter] != letter:
            parent[letter] = parent[parent[letter]]   # Path compression
            letter = parent[letter]
        return letter

    for (true_letter, read_letter), times in confusion_counts.items():
        if times >= 3:   # Errors occurring less frequently are considered random noise
            parent[find_root(true_letter)] = find_root(read_letter)

    groups = {}
    for letter in all_letters:
        groups.setdefault(find_root(letter), []).append(letter)
    return sorted(sorted(members) for members in groups.values())


# --------------------------------------------------------------------------- step 3
def worldcover_tile_name(lat, lon):
    """Get the WorldCover tile name (3x3 degree grid), e.g. N45E027."""
    return f"N{3 * math.floor(lat / 3):02d}E{3 * math.floor(lon / 3):03d}"


def compute_terrain_fractions(places, tiles_dir=None, radius_km=1.0):
    """
    For each location, take a circle with radius radius_km from the WorldCover
    map and calculate the proportion occupied by each terrain type.

    places: DataFrame with locality_id, latitude, longitude.
    """
    import rasterio
    from rasterio.windows import from_bounds

    rows = []
    opened_tiles = {}
    for _, place in places.iterrows():
        tile = worldcover_tile_name(place.latitude, place.longitude)
        if tile not in opened_tiles:
            local_file = (Path(tiles_dir) / f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
                          if tiles_dir else None)
            source = str(local_file) if local_file is not None and local_file.exists() \
                else WORLDCOVER_URL.format(tile=tile)
            opened_tiles[tile] = rasterio.open(source)
        dataset = opened_tiles[tile]

        # A square around the point: 1 degree of latitude ~ 111.32 km.
        # Longitude is adjusted using cos(latitude).
        lat_margin = radius_km / 111.32
        lon_margin = radius_km / (111.32 * math.cos(math.radians(place.latitude)))
        window = from_bounds(place.longitude - lon_margin, place.latitude - lat_margin,
                             place.longitude + lon_margin, place.latitude + lat_margin,
                             dataset.transform)
        pixels = dataset.read(1, window=window, boundless=True, fill_value=0)

        # Keep only pixels inside the circle (inscribed in the square).
        height, width = pixels.shape
        row_idx, col_idx = np.mgrid[0:height, 0:width]
        inside_circle = (((row_idx - (height - 1) / 2) / (height / 2)) ** 2
                         + ((col_idx - (width - 1) / 2) / (width / 2)) ** 2) <= 1
        codes = pixels[inside_circle & (pixels > 0)]

        pixel_counts = dict.fromkeys(TERRAIN_TYPES, 0.0)
        for code, count in zip(*np.unique(codes, return_counts=True)):
            pixel_counts[WORLDCOVER_CODE_TO_TERRAIN.get(int(code), "other")] += count
        total = sum(pixel_counts.values()) or 1
        rows.append({"locality_id": place.locality_id,
                     **{terrain: n / total for terrain, n in pixel_counts.items()}})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- step 4
def build_confusion_counts(known_readings, letter_groups, locality_index):
    """
    Count how often, at location l, a true letter a was read as the letter at
    position b within its group.

    Result: counts[location, true_letter, observed_letter_index_within_group].
    """
    alphabet = [letter for group in letter_groups for letter in group]
    letter_index = {letter: i for i, letter in enumerate(alphabet)}
    group_of = {letter: g for g, group in enumerate(letter_groups) for letter in group}
    index_in_group = {letter: group.index(letter) for group in letter_groups for letter in group}

    counts = np.zeros((len(locality_index), len(alphabet), LETTERS_PER_GROUP))
    for locality, true_ring, ring_read in zip(known_readings.locality_id,
                                              known_readings.true_ring,
                                              known_readings.ring_read):
        if true_ring is None or locality not in locality_index:
            continue
        for true_letter, read_letter in zip(true_ring, ring_read):
            if read_letter != "?" and group_of[true_letter] == group_of[read_letter]:
                counts[locality_index[locality], letter_index[true_letter],
                       index_in_group[read_letter]] += 1
    return counts, alphabet, group_of, index_in_group


def fit_confusion_matrices(counts, terrain_weights, iterations=300):
    """
    Learn confusion[terrain_type, true_letter, observed_letter] - the probability
    of reading letter b when the true letter is a.

    terrain_weights[l, k] - the proportion of terrain type k at location l.
    These values are predefined from the map and are not learned.

    EM algorithm:
      E-step: each observation is distributed among terrain types proportionally
              to the terrain proportion at the location and the current error probability.
      M-step: probabilities are recalculated from these weighted observations
              (+0.01 smoothing).
    """
    n_terrains = terrain_weights.shape[1]
    confusion = np.full((n_terrains, counts.shape[1], LETTERS_PER_GROUP), 1 / LETTERS_PER_GROUP)
    for _ in range(iterations):
        prob_in_place = np.einsum("lk,kab->lab", terrain_weights, confusion) + 1e-12
        responsibility = np.einsum("lk,kab->lkab", terrain_weights, confusion) / prob_in_place[:, None]
        new_counts = np.einsum("lab,lkab->kab", counts, responsibility) + 1e-2
        confusion = new_counts / new_counts.sum(axis=2, keepdims=True)
    return confusion


def heldout_log_likelihood(counts, terrain_weights, seed=0):
    """
    Model evaluation: 70% of observations are used for training, while 30%
    are held out to evaluate how well the model predicts them
    (average log-likelihood per letter).
    """
    rng = np.random.default_rng(seed)
    train_counts = rng.binomial(counts.astype(int), 0.7)
    test_counts = counts - train_counts
    confusion = fit_confusion_matrices(train_counts, terrain_weights)
    predicted = np.einsum("lk,kab->lab", terrain_weights, confusion) + 1e-12
    return (test_counts * np.log(predicted)).sum() / max(test_counts.sum(), 1)


# --------------------------------------------------------------------------- step 5
def find_missing_stork_readings(known_or_all_readings, register, min_distance_km):
    """
    Ring readings of Ciconia ciconia located farther than min_distance_km from
    any registered stork are assumed to belong to an unregistered stork.

    We select the location with the largest number of such readings.
    """
    registered_storks = register[register.species == "Ciconia ciconia"]
    stork_readings = known_or_all_readings[known_or_all_readings.species == "Ciconia ciconia"].copy()
    stork_readings["dist_to_nearest_registered"] = [
        distance_km(lat, lon, registered_storks.ringed_latitude.values,
                    registered_storks.ringed_longitude.values).min()
        for lat, lon in zip(stork_readings.latitude, stork_readings.longitude)
    ]
    far_readings = stork_readings[stork_readings.dist_to_nearest_registered > min_distance_km]
    if far_readings.empty:
        sys.exit("No stork readings found far from registered storks; try a smaller --far-km value.")
    target_locality = far_readings.locality_id.value_counts().index[0]
    return target_locality, far_readings[far_readings.locality_id == target_locality]


def decode_ring(stork_readings, terrain_mix_at_place, confusion, alphabet, group_of, index_in_group):
    """
    For each ring position, test every letter in the alphabet as a candidate for
    the true letter:
      - observed letter from another group -> strong penalty (log 1e-6);
      - otherwise probability = sum_k terrain_proportion_k * confusion[k, candidate, observed].

    Log-probabilities are summed across all readings, and the candidate with
    the highest value is selected.
    """
    decoded_letters = []
    for position in range(RING_LENGTH):
        log_likelihood = np.zeros(len(alphabet))
        for ring_read in stork_readings.ring_read:
            read_letter = ring_read[position]
            if read_letter == "?":
                continue
            for candidate_idx, candidate in enumerate(alphabet):
                if group_of[candidate] != group_of[read_letter]:
                    log_likelihood[candidate_idx] += np.log(1e-6)
                else:
                    prob = terrain_mix_at_place @ confusion[:, candidate_idx, index_in_group[read_letter]]
                    log_likelihood[candidate_idx] += np.log(max(prob, 1e-9))

        posterior = np.exp(log_likelihood - log_likelihood.max())
        posterior /= posterior.sum()
        top3 = posterior.argsort()[::-1][:3]
        decoded_letters.append(alphabet[top3[0]])
        print(f"Position {position + 1}: "
              + "  ".join(f"{alphabet[i]}={posterior[i]:.3f}" for i in top3))
    return "".join(decoded_letters)


# --------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("observations")
    parser.add_argument("register")
    parser.add_argument("--landcover", default="landcover.csv")
    parser.add_argument("--tiles", default=None, help="folder containing local WorldCover tiles")
    parser.add_argument("--radius", type=float, default=1.0)
    parser.add_argument("--far-km", type=float, default=20.0,
                        help="stork readings farther than this distance from any registered stork are considered to belong to an unregistered stork")
    args = parser.parse_args()

    observations = pd.read_csv(args.observations)
    register = pd.read_csv(args.register)

    # Step 1
    all_readings = match_readings_to_registered_birds(observations, register)
    known_readings = all_readings[all_readings.true_ring.notna()]
    print(f"{len(known_readings)}/{len(all_readings)} readings matched to registered birds")

    # Step 2
    letter_groups = find_letter_groups(known_readings)
    print("Similar-letter groups:", ["".join(g) for g in letter_groups])

    # Step 5 (part 1): we need to identify the missing stork's location before
    # calculating the terrain composition there.
    target_locality, stork_readings = find_missing_stork_readings(all_readings, register, args.far_km)
    first = stork_readings.iloc[0]
    print(f"Unregistered stork: {len(stork_readings)} readings in {target_locality} "
          f"({first.latitude:.5f}, {first.longitude:.5f}), {first.district}")

    # Step 3
    places_needed = pd.concat([
        known_readings[["locality_id", "latitude", "longitude"]],
        stork_readings[["locality_id", "latitude", "longitude"]],
    ]).drop_duplicates("locality_id")

    landcover_path = Path(args.landcover)
    if landcover_path.exists():
        terrain_table = pd.read_csv(landcover_path)
    else:
        print(f"Calculating terrain composition for {len(places_needed)} locations "
              f"(WorldCover, radius {args.radius} km)...")
        terrain_table = compute_terrain_fractions(places_needed, args.tiles, args.radius)
        terrain_table.to_csv(landcover_path, index=False)
        print("Saved to", landcover_path)
    terrain_table = terrain_table.set_index("locality_id")
    if target_locality not in terrain_table.index:
        sys.exit(f"{target_locality} is missing from {landcover_path}")
    print("Terrain composition at the stork's location:",
          terrain_table.loc[target_locality, TERRAIN_TYPES].round(2).to_dict())

    # Step 4
    locality_list = [loc for loc in known_readings.locality_id.unique() if loc in terrain_table.index]
    locality_index = {loc: i for i, loc in enumerate(locality_list)}
    counts, alphabet, group_of, index_in_group = build_confusion_counts(
        known_readings, letter_groups, locality_index)

    soft_weights = terrain_table.loc[locality_list, TERRAIN_TYPES].values  # Terrain proportions
    hard_weights = np.eye(len(TERRAIN_TYPES))[soft_weights.argmax(axis=1)]  # Dominant terrain type only
    enough_data = counts.sum(axis=(1, 2)) >= 5  # Locations with >=5 observed letters

    score_soft = heldout_log_likelihood(counts[enough_data], soft_weights[enough_data])
    score_hard = heldout_log_likelihood(counts[enough_data], hard_weights[enough_data])
    print(f"Held-out log-likelihood: proportions={score_soft:.4f}  dominant type={score_hard:.4f}")

    use_soft = score_soft >= score_hard
    weights = soft_weights if use_soft else hard_weights
    confusion = fit_confusion_matrices(counts[enough_data], weights[enough_data])
    print("Selected model:", "terrain proportions mixture" if use_soft else "dominant terrain type")

    # Step 5 (part 2): decoding
    terrain_mix_at_place = terrain_table.loc[target_locality, TERRAIN_TYPES].values.astype(float)
    if not use_soft:
        terrain_mix_at_place = np.eye(len(terrain_mix_at_place))[terrain_mix_at_place.argmax()]

    ring = decode_ring(stork_readings, terrain_mix_at_place, confusion,
                       alphabet, group_of, index_in_group)
    print("\nDECODED RING:", ring)
    print("FLAG: SIGMOID_" + ring)


if __name__ == "__main__":
    main()
