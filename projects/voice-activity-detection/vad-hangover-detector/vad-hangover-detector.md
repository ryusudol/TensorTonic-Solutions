## Why a hangover?

The energy of a word falls off gradually at its end, and consonants such as the t in stop are quiet. A detector without a hangover cuts the word short and often splits it in two. G.729 Annex B, the silence compression scheme standardized for telephone speech in 1996, and the WebRTC detector both hold their speech decision for a short while after the signal drops. The price is that a little silence after each word is marked as speech, which is usually harmless because cutting off a word is worse for a listener than sending a few extra frames.

## Why the threshold fails in noise

A fixed threshold only measures loudness. Once background noise is as loud as the threshold, every frame looks like speech. You will see this happen in the notebook, which is why later steps look at the shape of the sound instead of its loudness.