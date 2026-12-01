import numpy as np
from tqdm import tqdm

def train_SORS(Xin, num_stages):
    """
    Vanilla SORS where the input and output are the same.
    The RMSE to be reduced over time is on non-tested locations.
    Inputs:
        Xin: Input (observed) data matrix, NxL, N samples, L dimensions
        num_stages: Number of locations to be observed
    Outputs:
        stage_locs: Ordered sequence of locations (length of num_stages)
        Dict: Dictionaries (basis matrices) one per number of locations (lis of length num_stages)

    """
    num_samples = Xin.shape[0]
    num_locs    = Xin.shape[1]
    stage_locs  = []
    Dict        = [None] * num_stages
    for s in range(num_stages):

        # What are the locations left?
        locs_left = np.setdiff1d(np.arange(num_locs), stage_locs)

        # Find out which location is best to pick
        rmse = np.zeros(len(locs_left))

        if len(locs_left) > 1:
            for k in range(len(locs_left)):
                # select one location from the 'left' locations
                # and combine it with the previous selected ones
                locs_to_test = stage_locs + [locs_left[k]]

                # Sparse observations
                Y = Xin[:, locs_to_test]

                # Learn the dictionary: Solve X = DY
                D = np.linalg.lstsq(Y, Xin, rcond=None)[0]

                # Reconstruct
                Xin_rec = np.dot(Y, D)

                # Compute RMSE for the untested locations
                untested_locs = np.setdiff1d(np.arange(num_locs), locs_to_test)
                rmse[k] = np.sqrt(np.mean(np.square(Xin[:, untested_locs]-Xin_rec[:, untested_locs])))

            # Pick the location that minimizes RMSE
            locs_selected = locs_left[np.argmin(rmse)]
            stage_locs = stage_locs + [locs_selected]

        elif len(locs_left) == 1:
            locs_selected = locs_left[0]
            stage_locs = stage_locs + [locs_selected]

        else:
            print("Fatal Error (SORS): No locations left!!!")
            return -1

        # Learn D with the locations tested
        Y = Xin[:,stage_locs]
        Dict[s] = np.linalg.lstsq(Y, Xin, rcond=None)[0]

    return(stage_locs, Dict)

def train_SORS_v3(Xin, Xout, num_stages):
    """
    SORS training vs3.
    Here the regression is between noisy and clean data. Moreover, the RMSE to be reduced over time is computed over all
    locations (in vs2, it is on non-tested locations, maybe not changing much the result)
    Inputs:
        Xin: Input (observed) data matrix, NxL, N samples, L dimensions
        Xout: Output data matrix, NxL, N samples, L dimensions
        num_stages: Number of locations to be observed
    Outputs:
        stage_locs: Ordered sequence of locations (length of num_stages)
        Dict: Dictionaries (basis matrices) one per number of locations (lis of length num_stages)
    """

    num_samples = Xin.shape[0]
    num_locs    = Xin.shape[1]
    stage_locs  = []
    Dict        = [None] * num_stages
    for s in range(num_stages):

        # What are the locations left?
        locs_left = np.setdiff1d(np.arange(num_locs), stage_locs)

        # Find out which location is best to pick
        rmse = np.zeros(len(locs_left))

        for k in range(len(locs_left)):
            # select one location from the 'left' locations
            # and combine it with the previous selected ones
            locs_to_test = stage_locs + [locs_left[k]]

            # Sparse observations
            Y = Xin[:, locs_to_test]

            # Learn the dictionary: Solve X = DY
            D = np.linalg.lstsq(Y, Xout, rcond=None)[0]

            # Reconstruct
            Xout_rec = np.dot(Y, D)

            # Compute RMSE for ALL locations
            untested_locs = np.setdiff1d(np.arange(num_locs), locs_to_test)
            rmse[k] = np.sqrt(np.mean(np.square(Xout-Xout_rec)))

        # Pick the location that minimizes RMSE
        locs_selected = locs_left[np.argmin(rmse)]
        stage_locs = stage_locs + [locs_selected]

        # Learn D with the locations tested
        Y = Xin[:,stage_locs]
        Dict[s] = np.linalg.lstsq(Y, Xout, rcond=None)[0]

    return(stage_locs, Dict)

def greedy_stage_selection(Xin, num_stages):
    """
    Selects indices of Xin columns iteratively to minimize reconstruction error
    on untested locations using a greedy forward stepwise approach.

    In each iteration, the algorithm identifies the single best column to add
    from the available pool by minimizing the Root Mean Squared Error (RMSE)
    of the reconstruction for all columns not yet selected.

    Parameters:
    -----------
    Xin : numpy.ndarray
        The input data matrix of shape (num_samples, num_locs).
    num_stages : int
        The number of selection iterations to perform (the total number of
        locations to select).

    Returns:
    --------
    stage_locs : list of int
        The ordered list of selected column indices from Xin.
    Dict : list of numpy.ndarray
        A list of dictionary matrices where Dict[s] is the least-squares
        solution for stage 's', having shape (s+1, num_locs).

    Raises:
    -------
    ValueError
        If num_stages is greater than the total number of columns in Xin
        or if num_stages is non-positive.
    TypeError
        If Xin is not a numpy ndarray.

    Notes:
    ------
    - Progress is tracked via a tqdm progress bar.
    - Uses 'residuals' from np.linalg.lstsq for optimized error calculation.
    """
    # --- 1. Basic Shape and Type Checks ---
    if not isinstance(Xin, np.ndarray):
        raise TypeError("Xin must be a numpy ndarray.")

    num_samples, num_locs = Xin.shape

    # --- 2. Logic Validation ---
    if num_stages > num_locs:
        raise ValueError(
            f"num_stages ({num_stages}) cannot be greater than the "
            f"number of available locations ({num_locs})."
        )

    if num_stages <= 0:
        raise ValueError("num_stages must be a positive integer.")

    # --- 3. Initialization ---
    stage_locs = []
    Dict = [None] * num_stages
    available_locs = list(range(num_locs))

    # --- 4. Main Greedy Selection Loop ---
    # tqdm provides the progress bar and ETA in the terminal
    for s in tqdm(range(num_stages), desc="SORS Training Stages", unit="stage"):

        if len(available_locs) == 1:
            best_loc = available_locs[0]
        else:
            rmse_scores = []

            for loc in available_locs:
                # Test adding this specific location
                test_indices = stage_locs + [loc]
                Y = Xin[:, test_indices]

                # Fast error check using lstsq residuals
                _, residuals, _, _ = np.linalg.lstsq(Y, Xin, rcond=None)

                # Mask to identify columns NOT in our test set
                untested_mask = np.ones(num_locs, dtype=bool)
                untested_mask[test_indices] = False

                # Calculate RMSE only for the untested locations
                untested_residuals = residuals[untested_mask]
                mse = np.sum(untested_residuals) / (num_samples * np.sum(untested_mask))
                rmse_scores.append(np.sqrt(mse))

            # Identify location with minimum error
            best_idx_in_available = np.argmin(rmse_scores)
            best_loc = available_locs[best_idx_in_available]

        # Update selection and available pool
        stage_locs.append(best_loc)
        available_locs.remove(best_loc)

        # Pre-compute and store the dictionary for the current set of locations
        Y_final = Xin[:, stage_locs]
        Dict[s] = np.linalg.lstsq(Y_final, Xin, rcond=None)[0]

    return stage_locs, Dict

def reconstruct_stages(Xin, stage_locs, Dict):
    """
    Reconstructs data across multiple stages using cumulative column selection.

    For each stage 's', the function selects the first (s+1) specified columns
    from Xin and performs a matrix multiplication with a corresponding
    dictionary matrix from Dict.

    Parameters:
    -----------
    Xin : numpy.ndarray
        The input data matrix of shape (N, L).
        N number of samples, L number of locations (of visual field).
    stage_locs : list or numpy.ndarray
        Indices of columns in Xin to be used across the stages.
    Dict : list of numpy.ndarray
        A list where each element Dict[s] is a dictionary matrix
        of shape (s+1, L) corresponding to stage s.

    Returns:
    --------
    Xout_rec : numpy.ndarray
        A 3D array of shape (N, M, len(stage_locs)) containing the
        reconstructed data for each stage.
    """
    # Initialize the output: (Rows, Cols, Number of Stages)
    num_stages = len(stage_locs)
    N, L = Xin.shape
    Xout_rec = np.zeros((N, L, num_stages))

    for s in range(num_stages):
        # 1. Select the cumulative set of column indices for this stage
        # e.g., if s=0, uses [stage_locs[0]]
        # e.g., if s=2, uses [stage_locs[0], stage_locs[1], stage_locs[2]]
        current_indices = stage_locs[:s+1]

        # 2. Extract the sub-matrix Y
        # Shape: (N, s+1)
        Y = Xin[:, current_indices]

        # 3. Retrieve the dictionary for this stage
        # Shape: (s+1, L)
        D = Dict[s]

        # 4. Reconstruct via dot product
        # (N, s+1) @ (s+1, L) -> (N, L)
        Xout_rec[:, :, s] = np.dot(Y, D)

    return Xout_rec

def test_SORS(Xin, Dict, stage_locs):
    """
    Tests SORS using given locations and learned order of locations
    """
    Xout_rec = np.zeros((Xin.shape[0], Xin.shape[1], len(stage_locs)))
    for s in range(len(stage_locs)):
        Y = Xin[:, stage_locs[:s+1]]
        D = Dict[s]
        Xout_rec[:, :, s] = np.dot(Y, D)

    return Xout_rec
