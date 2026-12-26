"""
Export a model to ONNX, to use it without PyTorch. See docs/ONNX.md
"""
import argparse
import copy
import json
import math
import os

import moduleconf
import torch
import torch.nn as nn

from .Util import makeFrame

OPSET = 18


def continuousBernoulliMean(logits):
    """
    The mean of torch.distributions.ContinuousBernoulli, without its rounding errors when the logits
    are close to zero. They are larger after the export, because ONNX does not have log1p.
    """
    # the distribution limits the probabilities to [eps, 1-eps]
    eps = torch.finfo(torch.float).eps
    limit = math.log((1-eps)/eps)
    logits = logits.clamp(-limit, limit)

    isSmall = logits.abs()<0.5
    square = logits*logits
    series = logits*(1/12 - square*(1/720 - square/30240))

    # avoid dividing by zero where the series is used
    x = torch.where(isSmall, torch.ones_like(logits), logits)
    return 0.5 + torch.where(isSmall, series, 0.5/torch.tanh(x/2) - 1/x)


class GroupNormByAxis(nn.Module):
    """
    Same as nn.GroupNorm for [N, C, T, F], but computes the mean one axis at a time. The runtimes may
    add the millions of values of a group one after the other, and lose a part of the precision.
    """
    def __init__(self, norm):
        super().__init__()
        self.num_groups = norm.num_groups
        self.eps = norm.eps
        self.weight = nn.Parameter(norm.weight.detach().view(1, -1, 1, 1))
        self.bias = nn.Parameter(norm.bias.detach().view(1, -1, 1, 1))

    def mean(self, x):
        for dim in (-1, -2, -3):
            x = x.mean(dim = dim, keepdim = True)
        return x

    def forward(self, x):
        groups = x.unflatten(1, (self.num_groups, -1))
        groups = groups - self.mean(groups)
        variance = self.mean(groups*groups)
        result = (groups/torch.sqrt(variance+self.eps)).flatten(1, 2)
        return result*self.weight + self.bias


class Network(nn.Module):
    """ from the mel spectrogram of a segment to the vectors that define the score of all intervals """
    def __init__(self, model, nFrame):
        super().__init__()
        self.backbone = copy.deepcopy(model.backbone)
        self.scorer = model.scorer

        for i, module in enumerate(self.backbone.downConv):
            if isinstance(module, nn.GroupNorm):
                self.backbone.downConv[i] = GroupNormByAxis(module)

        self.outputIndices = torch.tensor(model.targetMIDIPitch)

        # the length of a segment is fixed, so the position embeddings are constants
        self.posEmbedCache = {}
        self.exampleInput = torch.zeros(1, nFrame, model.conf.n_mels, model.conf.nExtraWins+1)
        self.backbone(self.exampleInput, self.outputIndices, self.posEmbedCache)

    def forward(self, features):
        ctx = self.backbone(features, self.outputIndices, self.posEmbedCache)
        q, k, diag = self.scorer.project(ctx)
        return ctx[0], q[0], k[0], diag[0].squeeze(-1)


class Attributes(nn.Module):
    """ from the features at both ends of the detected intervals to the attributes of the events """
    def __init__(self, model):
        super().__init__()
        self.velocityPredictor = model.velocityPredictor
        self.refinedOFPredictor = model.refinedOFPredictor

    def forward(self, ctx):
        # [nEvent, 2, size]: the features at the first and at the last frame of each interval
        begin, end = ctx.unbind(dim = 1)
        x = torch.cat([begin, end, begin*end], dim = -1)
        velocity = self.velocityPredictor(x).argmax(dim = -1)

        logits, presence = self.refinedOFPredictor(x).chunk(2, dim = -1)

        # as in TransKun.transcribeFrames
        refinement = torch.clamp((continuousBernoulliMean(logits)-0.5)/0.99, -0.5, 0.5)

        return velocity, refinement, presence


def numberOfFrames(model):
    nSample = math.ceil(model.segmentSizeInSecond*model.fs)
    return makeFrame(torch.zeros(1, nSample), model.hopSize, model.windowSize).shape[-2]


@torch.no_grad()
def exportOnnx(model, outputPath):
    """ write the networks, the constants for computing the input features, and the parameters """
    if not model.useInnerProductScorer or model.scorer.lengthScaling != "linear":
        raise ValueError("only the models with the scaled inner product scorer can be exported")

    model = model.cpu().eval()
    os.makedirs(outputPath, exist_ok = True)
    nFrame = numberOfFrames(model)

    network = Network(model, nFrame).eval()
    torch.onnx.export(network, (network.exampleInput,), os.path.join(outputPath, "network.onnx"),
                      input_names = ["features"], output_names = ["ctx", "q", "k", "diag"],
                      opset_version = OPSET, dynamo = True, external_data = False, verbose = False)

    size = model.conf.baseSize*model.conf.scoringExpansionFactor
    torch.onnx.export(Attributes(model).eval(), (torch.zeros(3, 2, size),), os.path.join(outputPath, "attributes.onnx"),
                      input_names = ["ctx"], output_names = ["velocity", "refinement", "presence"],
                      dynamic_shapes = ({0: torch.export.Dim("nEvent", min = 1)},),
                      opset_version = OPSET, dynamo = True, external_data = False, verbose = False)

    extractor = model.framewiseFeatureExtractor
    spectrum = extractor.spectrogramExtractor
    windows = spectrum.win.unsqueeze(0)
    if spectrum.nExtraWins>0:
        windows = torch.cat([windows, spectrum.winGen.get().t()], dim = 0)

    arrays = {"windows": windows, "melFilters": extractor.freq2mels}
    for name in arrays:
        arrays[name].contiguous().numpy().astype("<f4").tofile(os.path.join(outputPath, name+".f32"))

    parameters = {"fs": model.fs,
                  "hopSize": model.hopSize,
                  "windowSize": model.windowSize,
                  "segmentSizeInSecond": model.segmentSizeInSecond,
                  "segmentHopSizeInSecond": model.segmentHopSizeInSecond,
                  "nFrame": nFrame,
                  "logEps": extractor.eps,
                  "pitches": model.targetMIDIPitch,
                  "shapes": {name: list(arrays[name].shape) for name in arrays}}

    with open(os.path.join(outputPath, "parameters.json"), "w") as f:
        json.dump(parameters, f, indent = "\t")


def main():
    pretrainedDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrained")

    argumentParser = argparse.ArgumentParser(description = "export a model to ONNX, to use it without PyTorch")
    argumentParser.add_argument("outputPath", help = "path to the output folder")
    argumentParser.add_argument("--weight", default = os.path.join(pretrainedDir, "2.0.pt"), help = "path to the pretrained weight")
    argumentParser.add_argument("--conf", default = os.path.join(pretrainedDir, "2.0.conf"), help = "path to the model conf")
    args = argumentParser.parse_args()

    confManager = moduleconf.parseFromFile(args.conf)
    model = confManager["Model"].module.TransKun(conf = confManager["Model"].config)

    checkpoint = torch.load(args.weight, map_location = "cpu")
    model.load_state_dict(checkpoint.get("best_state_dict", checkpoint["state_dict"]), strict = False)

    exportOnnx(model, args.outputPath)


if __name__ == "__main__":
    main()
