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


class RunningInnerProductDecoder:
    """
    Same as decodeInnerProduct, for a sequence that gets longer and whose last frames can still change.

    The search goes from the first frame to the last one, so what has been found for the frames that do not change
    is kept.
    """
    def __init__(self, nTrack, maxT, size):
        self.q = torch.zeros(nTrack, maxT, size)
        self.k = torch.zeros(nTrack, maxT, size)
        self.T = 0

        # the best score of the frames from the first one to each frame
        self.best = np.zeros((nTrack, maxT), dtype = np.float32)

        # the beginning of the interval that ends at each frame in the best solution, -1 if there is none
        self.intervalBegin = np.full((nTrack, maxT), -1, dtype = np.int64)
        self.hasSingle = np.zeros((nTrack, maxT), dtype = bool)

        # the last frame at which something ends in the best solution, up to each frame. -1 if there is none
        self.lastEnd = np.full((nTrack, maxT), -1, dtype = np.int64)

    @torch.no_grad()
    def update(self, begin, q, k, diag):
        """
        Replace the frames from begin on. The arguments are the ones of decodeInnerProduct, for these frames.
        """
        assert begin <= self.T, "the frames must follow the previous ones"
        n = q.shape[1]
        self.T = T = begin+n
        self.q[:, begin:T] = q
        self.k[:, begin:T] = k

        diag = diag.float().cpu().numpy()
        single = np.maximum(diag, 0)
        self.hasSingle[:, begin:T] = diag>0

        # [nTrack, end-begin, beginning of the interval]
        score = torch.bmm(self.q[:, begin:T], self.k[:, :T].transpose(1, 2))
        frames = torch.arange(T, dtype = torch.float)
        score *= frames[begin:].unsqueeze(1) - frames.unsqueeze(0)
        score = score.numpy()

        for t in range(begin, T):
            i = t-begin
            self.intervalBegin[:, t] = -1

            if t == 0:
                self.best[:, 0] = single[:, 0]
            else:
                candidates = self.best[:, :t] + score[:, i, :t]
                bestCandidate = candidates.max(axis = 1)
                skip = self.best[:, t-1]

                tracks = np.flatnonzero(bestCandidate > skip)
                if len(tracks)>0:
                    self.intervalBegin[tracks, t] = candidates[tracks].argmax(axis = 1)

                self.best[:, t] = np.maximum(bestCandidate, skip) + single[:, i]

            something = self.hasSingle[:, t] | (self.intervalBegin[:, t] >= 0)
            self.lastEnd[:, t] = np.where(something, t, self.lastEnd[:, t-1] if t>0 else -1)

    def decode(self, since = 0):
        """
        returns the best intervals of each track, that end at the frame since or after it
        """
        result = []
        for idx in range(len(self.best)):
            curResult = []
            t = int(self.lastEnd[idx, self.T-1]) if self.T>0 else -1

            while t >= since:
                if self.hasSingle[idx, t]:
                    curResult.append((t, t))

                begin = int(self.intervalBegin[idx, t])
                if begin >= 0:
                    curResult.append((begin, t))
                    t = int(self.lastEnd[idx, begin])
                else:
                    t = int(self.lastEnd[idx, t-1]) if t>0 else -1

            result.append(curResult[::-1])

        return result

    def certaintyOfEnds(self, path, nLast = 4):
        """
        How sure it is that the last interval of each track is finished.

        path -- what decode() returns
        nLast -- an interval that lasts until one of the last nLast frames is not finished
        returns for each track the difference between the score of the best solution, and the one of the best
                solution where this interval is not finished. None if the track has no interval
        """
        result = []
        for idx, intervals in enumerate(path):
            if len(intervals) == 0:
                result.append(None)
                continue

            begin = intervals[-1][0]
            ends = torch.arange(max(begin+1, self.T-nLast), self.T)
            if len(ends) == 0:
                result.append(0.0)
                continue

            lasting = float(self.best[idx, begin]) + float(((self.q[idx, ends]@self.k[idx, begin])*(ends-begin)).max())
            result.append(float(self.best[idx, self.T-1])-lasting)

        return result
