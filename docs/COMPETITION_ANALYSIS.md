# Competition analysis

Source: the public Haggle pages (haggle.hackclub.com and the Caught Slacking competition page), read on
2026-12-16, plus the training data.

## Task and metric

Given a coding-session screen timelapse, predict the intervals (pairs of video seconds) in which the
person is not working on their project. The score is F1 over overlapping seconds, pooled over all
videos: 2 x overlap / (total actual length + total predicted length), and 1.0 when both are empty.
Overlap is the summed intersection of predicted and actual intervals, so predicted intervals inside a
video must not overlap each other. The implementation is `slacking/metric.py` and is covered by tests.

Evaluation runs on 1,555 timelapses from 120 people who are not in the training data. The page states
that flagging every second scores under 0.1; measured on the training labels it is 0.0825.

## Rules and logistics

* Solo entries only, ages 13 to 18. Coding has to be done in VS Code with Hackatime running; hours in
  browser notebooks do not count. Commit at least every 30 minutes.
* The round closes Dec 30 (the page gives no year) and runs three weeks.
* Training data: 6,060 timelapses from 424 people, each with the seconds a reviewer marked unfocused.
  Only this data is used; no external datasets, no pretrained weights.

## Submission contract: not published

The competition page says that what the code receives and how it runs "comes with shipping", and
shipping had not opened when this was written. Nothing is known about the `predict.py` command line,
input format, output file format, runtime limit, hardware or network access. `predict.py` in this
repository is therefore explicitly provisional (single video to JSON, and a batch mode), and it will
be adapted once the contract appears. The score function only tells us the shape of the prediction: one
list of [start, end] pairs per timelapse, in input order.

## Consequences for the design

* Generalisation to unseen people is the whole game, so all validation is by participant.
* Inference must work offline and without video URLs, so no feature may depend on the video host.
* Runtime limits are unknown, so decode cost matters: about 150 to 500 frames per second per core
  today, which means a 1,555-video test set is a matter of tens of minutes on a multi-core machine.
