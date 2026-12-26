from collections import defaultdict


def joinSegments(segments, mergeIncompleteEvent = True):
    """
    Join the events of overlapping segments.

    segments: a list of (beginTime, events) in chronological order, where beginTime
              is the time at which the segment begins. The times of the events are
              absolute, and each segment lists the events of a pitch in order.
    returns the list of the complete events. The events given are modified.

    An event that reaches the end of a segment is incomplete (hasOffset is False).
    The next segment covers the same moment with more context after it, therefore
    it is the one to trust for how the event ends. However, it cannot see
    the beginning of an event that started before it.
    """
    eventsByType = defaultdict(list)

    for beginTime, events in segments:
        for e in events:
            track = eventsByType[e.pitch]
            last = track[-1] if len(track)>0 else None

            if not mergeIncompleteEvent or last is None or e.start >= last.end:
                # an event without onset is the rest of an event that has not been detected
                if e.hasOnset:
                    track.append(e)

            elif not e.hasOnset:
                # the rest of the last event, or of a previous one if it ends before the last one starts
                if e.end > last.start:
                    last.end = e.end
                    last.hasOffset = e.hasOffset

            elif e.pitch < 0 and not last.hasOffset and last.start < beginTime:
                # A pedal pressed before this segment. When its beginning is not visible, the model
                # often detects the same press again, later than it really is.
                last.end = e.end
                last.hasOffset = e.hasOffset

            else:
                # the same event, now seen with its end
                track[-1] = e

    result = []
    for track in eventsByType.values():
        if len(track)>0:
            # nothing follows the last event, so it is considered as complete
            track[-1].hasOffset = True
        result.extend(e for e in track if e.hasOffset)

    return result
