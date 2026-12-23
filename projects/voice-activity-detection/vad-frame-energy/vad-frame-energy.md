## Why frames?

Speech changes quickly, but over 20 to 30 milliseconds its sound is roughly steady. Detectors therefore look at short frames, typically 25 ms long and starting every 10 ms, so neighbouring frames overlap and nothing between them is missed. At 8000 samples per second that is 200 samples per frame and a hop of 80 samples. The WebRTC voice activity detector, used in Chrome and many calling apps, works on frames of 10, 20 or 30 ms.

## Why decibels?

The loudest and quietest sounds in a recording can differ in power by a factor of a million. On a decibel scale that range becomes 60 dB, and equal steps feel roughly equally large to a listener. A rule written as a difference, such as 10 dB above the background, therefore means the same thing for quiet and loud recordings.