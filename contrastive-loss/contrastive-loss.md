# Implement Contrastive Loss (Siamese)

A Siamese network uses the same encoder for both members of a pair. Two recordings of the same speaker should land near each other in the embedding space. Recordings of different speakers should be far enough apart to tell them apart.

## What the label means

In this exercise **1 means similar** and **0 means dissimilar**. Some descriptions of contrastive loss use the opposite convention, so the meaning of the label matters as much as the formula.

Let $a$ and $b$ be the two embedding vectors, $d=\lVert a-b\rVert_2$ their Euclidean distance, and $m$ the positive margin.

- **Similar pair.** The loss is $d^2$. The farther the two points drift apart, the larger the penalty.
- **Dissimilar pair.** The loss is the squared shortfall from the margin. Once the distance reaches $m$, the pair contributes zero.

$$
\ell = y d^2 + (1-y)\max(0,m-d)^2
$$

The binary label $y$ selects one term. Each term carries its full weight.

## The same distance can mean different things

Take a margin of 3. Two embeddings at $[0,0]$ and $[2,0]$ are 2 units apart. If they come from the same speaker, their loss is $2^2=4$. If they come from different speakers, the gap still needs to grow by 1, so their loss is $1^2=1$.

Moving the second point to $[3,0]$ raises the similar-pair loss to 9 and brings the dissimilar-pair loss to zero. Moving it even farther no longer helps a dissimilar pair.

## What drives learning

The slope with respect to distance is $2d$ for similar pairs. For dissimilar pairs inside the margin it is $-2(m-d)$. The negative sign means increasing distance reduces the loss. A batch containing only dissimilar pairs already beyond the margin provides no incentive to move them.

Each row represents a separate pair. For the two losses 4 and 1, the sum is 5 and the mean is 2.5. Averaging keeps the scale comparable across different batch sizes.