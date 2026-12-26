"""
The semi-CRF decoder must return the best set of non-overlapping intervals.
It is checked against a slow but simple search written independently, and the
decoder used on the CPU is checked against the original one.
"""
import subprocess
import sys

import pytest
import torch

import transkun.CRF
from transkun.CRF import NeuralSemiCRFInterval, RunningInnerProductDecoder, decodeInnerProduct
from transkun.LayersTransformer import ScaledInnerProductIntervalScorer
from transkun.ModelTransformer import ModelConfig, TransKun


def randomScore(T, nBatch, seed, bias=0.0):
    gen = torch.Generator().manual_seed(seed)
    score = torch.randn(T, T, nBatch, generator=gen) + bias
    return score, torch.zeros(T-1, nBatch)


def bestTotal(score, start=0):
    """ the best total from frame start to the end. score: [end][begin] """
    T = len(score)
    best = [0.0]*T
    for t in range(T-1, start-1, -1):
        options = [0.0]
        if t < T-1:
            options = [best[t+1]] + [best[e]+score[e][t] for e in range(t+1, T)]
        best[t] = max(options) + max(score[t][t], 0.0)
    return best[start]


def totalOf(path, score):
    return sum(score[end][begin] for begin, end in path)


def assertValidPath(path, T, start=0):
    previous = start
    for begin, end in path:
        assert start <= begin <= end < T
        # intervals of a track may share a boundary frame, but never overlap
        assert begin >= previous
        previous = end
    assert len(set(path)) == len(path)


@pytest.mark.parametrize("T", [2, 3, 17, 60])
@pytest.mark.parametrize("bias", [-1.5, 0.0, 1.0])
def test_decode_is_optimal(T, bias):
    score, noise = randomScore(T, 5, seed=T, bias=bias)
    paths = NeuralSemiCRFInterval(score, noise).decode()

    assert len(paths) == 5
    for idx, path in enumerate(paths):
        table = score[:, :, idx].tolist()
        assertValidPath(path, T)
        assert totalOf(path, table) == pytest.approx(bestTotal(table), abs=1e-4)


def test_decode_from_a_start_position():
    T = 40
    starts = [0, 1, 20, 38, 39]
    score, noise = randomScore(T, len(starts), seed=1)
    paths = NeuralSemiCRFInterval(score, noise).decode(forcedStartPos=starts)

    for idx, (path, start) in enumerate(zip(paths, starts)):
        table = score[:, :, idx].tolist()
        assertValidPath(path, T, start)
        assert totalOf(path, table) == pytest.approx(bestTotal(table, start), abs=1e-4)


def test_decode_without_any_event():
    score = torch.full((30, 30, 3), -1.0)
    assert NeuralSemiCRFInterval(score, torch.zeros(29, 3)).decode() == [[], [], []]


def test_decode_known_intervals():
    score = torch.full((12, 12, 2), -1.0)
    # score: [end, begin, track]
    score[4, 0, 0] = 3.0
    score[9, 4, 0] = 3.0     # starts on the frame where the previous one ends
    score[6, 6, 1] = 2.0     # a single frame
    score[11, 11, 1] = 2.0   # the last frame alone
    paths = NeuralSemiCRFInterval(score, torch.zeros(11, 2)).decode()
    assert paths == [[(0, 4), (4, 9)], [(6, 6), (11, 11)]]


def test_ties_prefer_no_event():
    score = torch.zeros(10, 10, 1)
    assert NeuralSemiCRFInterval(score, torch.zeros(9, 1)).decode() == [[]]


def test_tracks_do_not_affect_each_other():
    score, noise = randomScore(35, 6, seed=3)
    together = NeuralSemiCRFInterval(score, noise).decode()
    alone = [NeuralSemiCRFInterval(score[:, :, i:i+1], noise[:, i:i+1]).decode()[0] for i in range(6)]
    assert together == alone


def randomVectors(T, nTrack, seed, size=16):
    gen = torch.Generator().manual_seed(seed)
    q, k = [torch.randn(nTrack, T, size, generator=gen) for _ in range(2)]
    # smoother over time than pure noise, to get events of various lengths
    k = -k.cumsum(1)/8
    return q, k, torch.randn(nTrack, T, generator=gen)


def scoreTable(q, k, diag):
    """ the table used by the original decoder, [end][begin][track] """
    T = q.shape[1]
    frames = torch.arange(T)
    table = torch.einsum("ped, pbd -> peb", q, k)*(frames.unsqueeze(1)-frames.unsqueeze(0)).abs()
    return (table+torch.diag_embed(diag)).permute(1, 2, 0).contiguous()


def decodeOriginal(q, k, diag, starts=None):
    T = q.shape[1]
    return NeuralSemiCRFInterval(scoreTable(q, k, diag), torch.zeros(T-1, len(q))).decode(forcedStartPos=starts)


@pytest.mark.parametrize("T", [2, 3, 63, 64, 65, 66, 129, 200])
def test_light_decoder_gives_the_same_result(T):
    vectors = randomVectors(T, 12, seed=T)
    expected = decodeOriginal(*vectors)
    assert sum(map(len, expected)) > 0
    assert decodeInnerProduct(*vectors) == expected

    starts = torch.randint(0, T, (12,), generator=torch.Generator().manual_seed(T)).tolist()
    assert decodeInnerProduct(*vectors, forcedStartPos=starts) == decodeOriginal(*vectors, starts)


@pytest.mark.parametrize("blockSize", [1, 7, 64, 1000])
def test_light_decoder_does_not_depend_on_the_block_size(blockSize):
    vectors = randomVectors(150, 6, seed=0)
    assert decodeInnerProduct(*vectors, blockSize=blockSize) == decodeOriginal(*vectors)


def test_light_decoder_with_ties():
    # small integers give exact scores, and many equal solutions
    gen = torch.Generator().manual_seed(0)
    q, k = [torch.randint(-1, 2, (20, 80, 3), generator=gen).float() for _ in range(2)]
    diag = torch.randint(-1, 2, (20, 80), generator=gen).float()
    assert decodeInnerProduct(q, k, diag) == decodeOriginal(q, k, diag)


def test_light_decoder_without_any_event():
    q = torch.ones(3, 90, 4)
    assert decodeInnerProduct(q, -q, -torch.ones(3, 90)) == [[], [], []]


def test_light_decoder_with_a_single_frame():
    q = torch.ones(2, 1, 4)
    assert decodeInnerProduct(q, q, torch.tensor([[1.0], [-1.0]])) == [[(0, 0)], []]


def runInSteps(vectors, steps, nChanged):
    """
    Give the frames in several steps. The last nChanged frames of each step are wrong, and given again correctly by
    the next one, as when the music that follows is not known yet.
    """
    q, k, diag = vectors
    nTrack, T, size = q.shape
    decoder = RunningInnerProductDecoder(nTrack, T, size)
    gen = torch.Generator().manual_seed(0)

    previous = 0
    for end in steps:
        begin = max(0, previous-nChanged)
        part = [v[:, begin:end].clone() for v in vectors]
        if end < T:
            for v in part:
                v[:, -nChanged:] += torch.randn(v[:, -nChanged:].shape, generator=gen)
        decoder.update(begin, *part)
        previous = end
    return decoder


@pytest.mark.parametrize("T", [1, 2, 3, 65, 200])
@pytest.mark.parametrize("step", [1, 7, 60, 1000])
def test_running_decoder_gives_the_same_result(T, step):
    vectors = randomVectors(T, 12, seed=T)
    decoder = runInSteps(vectors, [*range(step, T, step), T], nChanged=10)
    assert decoder.decode() == decodeInnerProduct(*vectors)


def test_running_decoder_at_each_step():
    # not only at the end: what is found is always the best for the frames that are known
    q, k, diag = randomVectors(90, 8, seed=2)
    decoder = RunningInnerProductDecoder(8, 90, q.shape[-1])
    for end in range(10, 91, 10):
        decoder.update(end-10, *[v[:, end-10:end] for v in (q, k, diag)])
        assert decoder.decode() == decodeInnerProduct(q[:, :end], k[:, :end], diag[:, :end])


@pytest.mark.parametrize("since", [0, 1, 57, 119, 120])
def test_running_decoder_can_return_the_last_intervals(since):
    vectors = randomVectors(120, 10, seed=4)
    decoder = runInSteps(vectors, [50, 120], nChanged=5)
    expected = [[e for e in path if e[1] >= since] for path in decodeInnerProduct(*vectors)]
    assert decoder.decode(since) == expected


def test_running_decoder_without_any_event():
    q = torch.ones(3, 90, 4)
    decoder = RunningInnerProductDecoder(3, 90, 4)
    assert decoder.decode() == [[], [], []]
    decoder.update(0, q, -q, -torch.ones(3, 90))
    assert decoder.decode() == [[], [], []]


def test_scores_of_the_intervals():
    vectors = randomVectors(80, 12, seed=9)
    decoder = runInSteps(vectors, [30, 80], nChanged=5)
    paths = decoder.decode()
    table = scoreTable(*vectors)
    assert any(begin == end for path in paths for begin, end in path)
    for idx, (path, scores) in enumerate(zip(paths, decoder.scoresOf(paths))):
        assert scores == pytest.approx([table[end, begin, idx].item() for begin, end in path], abs=1e-3)
        # otherwise they would not be a part of the best solution
        assert all(score > -1e-3 for score in scores)
    assert decoder.scoresOf([[]]*12) == [[]]*12


def test_certainty_of_the_ends():
    q, k, diag = randomVectors(60, 30, seed=6)
    # nothing ends in the last frames of the first tracks
    q[:15, 40:] = 0
    diag[:15, 40:] = -1
    decoder = RunningInnerProductDecoder(30, 60, q.shape[-1])
    decoder.update(0, q, k, diag)
    paths = decoder.decode()
    result = decoder.certaintyOfEnds(paths, nLast=5)

    table = scoreTable(q, k, diag)
    nFinished = 0
    for idx, path in enumerate(paths):
        score = table[:, :, idx].tolist()
        begin, end = path[-1]
        # the best total before this interval, then the interval lasts until one of the last frames
        before = bestTotal([row[:begin+1] for row in score[:begin+1]])
        lasting = max([before+score[t][begin] for t in range(max(begin+1, 55), 60)], default=bestTotal(score))
        assert result[idx] == pytest.approx(bestTotal(score)-lasting, abs=1e-3)
        assert result[idx] > -1e-3
        nFinished += end < 55
    assert 5 < nFinished < 30


def test_certainty_without_interval():
    decoder = RunningInnerProductDecoder(2, 20, 4)
    q = torch.ones(2, 20, 4)
    diag = -torch.ones(2, 20)
    diag[1, 19] = 3    # a single frame, at the end
    decoder.update(0, q, -q, diag)
    assert decoder.certaintyOfEnds(decoder.decode()) == [None, 0.0]


def test_running_decoder_refuses_a_gap():
    decoder = RunningInnerProductDecoder(1, 10, 4)
    with pytest.raises(AssertionError, match="follow"):
        decoder.update(3, torch.ones(1, 2, 4), torch.ones(1, 2, 4), torch.ones(1, 2))


def test_scorer_matches_its_projection():
    torch.manual_seed(0)
    scorer = ScaledInnerProductIntervalScorer(8, 2)
    ctx = torch.randn(2, 5, 30, 8)
    table, _ = scorer(ctx)
    q, k, diag = [v.flatten(0, 1) for v in scorer.project(ctx)]
    assert torch.allclose(table.flatten(-2, -1), scoreTable(q, k, diag.squeeze(-1)), atol=1e-5)


def smallModel():
    torch.manual_seed(0)
    conf = ModelConfig()
    conf.baseSize, conf.nHead, conf.nLayers, conf.nExtraWins = 8, 2, 1, 1
    model = TransKun(conf).eval()
    # a model that is not trained would not find any event
    model.scorer.map[0].weight.data *= 20
    return model


@torch.no_grad()
def test_transcribeFrames_uses_the_same_intervals_as_the_original_decoder(monkeypatch):
    model = smallModel()
    frames = torch.randn(2, 2, 100, 4096)
    starts = [0, 30, 99]*60
    expected = model.processFramesBatch(frames)[0].decode(forcedStartPos=starts)
    assert sum(map(len, expected)) > 100

    seen = []

    def record(*args, **kwargs):
        seen.append(decodeInnerProduct(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(transkun.CRF, "decodeInnerProduct", record)
    notes, lastP = model.transcribeFrames(frames, forcedStartPos=starts)
    assert seen == [expected]
    assert [len(n) for n in notes] == [sum(map(len, expected[:90])), sum(map(len, expected[90:]))]

    # the original decoder is still used elsewhere, and gives the same notes
    model.scorer.lengthScaling = "other"
    model.processFramesBatch = lambda frames, cache: (type("Original", (), {"decode": lambda self, **k: expected})(), model.computeContext(frames))
    again, lastAgain = model.transcribeFrames(frames, forcedStartPos=starts)
    assert len(seen) == 1 and lastAgain == lastP
    assert [[str(n) for n in batch] for batch in again] == [[str(n) for n in batch] for batch in notes]


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("name", ["viterbiBackward", "viterbi", "computeLogZ", "forward_backward"])
def test_functions_give_the_same_result_when_compiled(name):
    # they are only compiled on the versions of Python where it is supported
    module = sys.modules["transkun.CRF.NeuralSemiCRFInterval"]
    source = getattr(module, name)
    compiled = source if isinstance(source, torch.jit.ScriptFunction) else torch.jit.script(source)
    score, noise = randomScore(40, 6, seed=5)

    result, expected = compiled(score, noise), source(score, noise)
    if isinstance(expected, list):
        assert result == expected
    else:
        assert all(torch.equal(a, b) for a, b in zip(result, expected))


def test_import_without_warning():
    command = [sys.executable, "-W", "error::FutureWarning", "-c", "import transkun.transcribe"]
    result = subprocess.run(command, capture_output=True, text=True, cwd=transkun.__path__[0]+"/..")
    assert result.returncode == 0, result.stderr
