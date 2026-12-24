import numpy as np
import torch


@torch.no_grad()
def decodeInnerProduct(q, k, diag, forcedStartPos = None, blockSize = 64):
    """
    Find the best intervals from the vectors that define their scores, on the CPU.

    q, k -- the vectors for the end and for the beginning of an interval, with shape [nTrack, T, D].
            The score of the interval [begin, end] is (end-begin) * <q[end], k[begin]>
    diag -- the score of the intervals of a single frame, with shape [nTrack, T]
    forcedStartPos -- for each track, the frame from which it is decoded

    The result is the same as NeuralSemiCRFInterval.decode() with the scores given by
    ScaledInnerProductIntervalScorer, which are zero for the frames without event.
    The scores are computed for blockSize beginnings at a time, from the last one to the first one,
    so the whole [T, T, nTrack] table is never stored.
    """
    q, k, diag = q.float(), k.float(), diag.float()
    nTrack, T, _ = q.shape

    if forcedStartPos is None:
        forcedStartPos = [0]*nTrack

    q = q.transpose(-1, -2).contiguous()
    frames = torch.arange(T, dtype = torch.float)
    single = diag.clamp(min = 0).numpy()

    # the best score from each frame to the last one
    best = np.zeros((nTrack, T), dtype = np.float32)
    best[:, T-1] = single[:, T-1]

    # the end of the interval that starts at each frame in the best solution, 0 if there is none
    intervalEnd = np.zeros((nTrack, T), dtype = np.int64)

    for blockEnd in range(T-1, 0, -blockSize):
        blockBegin = max(blockEnd-blockSize, 0)

        # [nTrack, begin - blockBegin, end - blockBegin-1]
        score = torch.bmm(k[:, blockBegin:blockEnd], q[:, :, blockBegin+1:])
        score *= frames[blockBegin+1:].unsqueeze(0) - frames[blockBegin:blockEnd].unsqueeze(1)
        score = score.numpy()

        for t in range(blockEnd-1, blockBegin-1, -1):
            i = t-blockBegin
            candidates = score[:, i, i:] + best[:, t+1:]
            bestCandidate = candidates.max(axis = 1)
            skip = best[:, t+1]

            # only look for the position of the maximum when it is needed
            tracks = np.flatnonzero(bestCandidate > skip)
            if len(tracks)>0:
                intervalEnd[tracks, t] = candidates[tracks].argmax(axis = 1) + t+1

            best[:, t] = np.maximum(bestCandidate, skip) + single[:, t]

    # follow the best solution. Lists are much faster than arrays for reading single values
    intervalEnd = intervalEnd.tolist()
    hasSingle = (diag>0).tolist()

    result = []
    for idx in range(nTrack):
        curEnd = intervalEnd[idx]
        curSingle = hasSingle[idx]
        curResult = []

        t = forcedStartPos[idx]
        while t<T-1:
            if curSingle[t]:
                curResult.append((t, t))

            if curEnd[t]>0:
                curResult.append((t, curEnd[t]))
                t = curEnd[t]
            else:
                t += 1

        if curSingle[T-1]:
            curResult.append((T-1, T-1))

        result.append(curResult)

    return result
