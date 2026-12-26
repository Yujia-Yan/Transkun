"""
Make a clean recording sound like one made in less good conditions, always in the same way.

Each condition receives the audio, with shape [nSample, nChannel], its sampling rate and a random generator.
"""
import math

import torch

# the loudness of the music compared with the one of the noise (dB)
SNR = 20


def loudness(x):
    return x.square().mean().sqrt()


def noiseLike(shape, fs, slope, generator):
    """ noise whose power decreases by slope dB for each octave above 50 Hz, with a loudness of 1 """
    n = shape[0]
    spectrum = torch.fft.rfft(torch.randn(shape, generator=generator), dim=0)
    frequency = torch.fft.rfftfreq(n, 1/fs).clamp(min=1)
    gain = 10**(-slope*torch.log2(frequency/50).clamp(min=0)/20)
    gain[frequency < 20] = 0
    noise = torch.fft.irfft(spectrum*gain.unsqueeze(1), n=n, dim=0)
    return noise/loudness(noise)


def hiss(shape, fs, generator):
    """ the noise of a cheap microphone """
    return noiseLike(shape, fs, 0, generator)


def fan(shape, fs, generator):
    """ a computer or a ventilation """
    return noiseLike(shape, fs, 5, generator)


def hum(shape, fs, generator):
    """ a bad electric contact, 50 Hz and its harmonics """
    t = torch.arange(shape[0])/fs
    x = sum(torch.sin(2*math.pi*50*k*t+k)/k for k in range(1, 12)).unsqueeze(1).expand(shape)
    return x/loudness(x)


def clicks(shape, fs, generator):
    """ short noises: a keyboard, the pedals, a chair. About 3 for each second """
    x = torch.zeros(shape)
    n = round(0.03*fs)
    envelope = torch.exp(-torch.arange(n)/fs/0.004).unsqueeze(1)
    for _ in range(max(1, round(3*shape[0]/fs))):
        begin = int(torch.randint(0, max(1, shape[0]-n), (1,), generator=generator))
        part = x[begin:begin+n]
        part += (torch.randn(n, shape[1], generator=generator)*envelope)[:len(part)]
    return x/loudness(x)


NOISES = {"hiss": hiss, "fan": fan, "hum": hum, "clicks": clicks}


def addNoise(noise):
    def condition(x, fs, generator):
        return x+noise(x.shape, fs, generator)*loudness(x)*10**(-SNR/20)
    return condition


def quiet(x, fs, generator):
    """ a microphone that is far too quiet: only the lowest bits of 16 bit audio are used, plus its own noise """
    x = x/x.abs().max()*10**(-45/20)
    return torch.round((x+hiss(x.shape, fs, generator)*10**(-85/20))*2**15)/2**15


def saturated(x, fs, generator):
    """ a microphone that is far too loud: the peaks are cut """
    return (x/loudness(x)*0.5).clamp(-1, 1)


def phone(x, fs, generator):
    """ only the middle frequencies of one channel, as with a small microphone """
    spectrum = torch.fft.rfft(x.mean(1, keepdim=True), dim=0)
    frequency = torch.fft.rfftfreq(len(x), 1/fs).unsqueeze(1)
    return torch.fft.irfft(spectrum/(1+(150/frequency.clamp(min=1))**4).sqrt()/(1+(frequency/7000)**8).sqrt(), n=len(x), dim=0)


def room(x, fs, generator):
    """ the echo of a large room, that fades out in 1.2 s, as loud as the direct sound """
    n = round(1.2*fs)
    t = torch.arange(n)/fs
    echo = torch.randn(n, x.shape[1], generator=generator)*torch.exp(-6.9*t/1.2).unsqueeze(1)
    echo[:round(0.012*fs)] = 0
    echo = echo/echo.square().sum(0).sqrt()
    size = len(x)+n
    wet = torch.fft.irfft(torch.fft.rfft(x, n=size, dim=0)*torch.fft.rfft(echo, n=size, dim=0), n=size, dim=0)[:len(x)]
    return x+wet


CONDITIONS = {**{name: addNoise(noise) for name, noise in NOISES.items()},
              "quiet": quiet, "saturated": saturated, "phone": phone, "room": room}


def apply(name, x, fs):
    """ name -- one of CONDITIONS, or several joined by + """
    generator = torch.Generator().manual_seed(0)
    for part in name.split("+"):
        x = CONDITIONS[part](x, fs, generator)
    # as recorded by a sound card
    return x.clamp(-1, 1)
