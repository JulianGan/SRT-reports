# Experiment 1–2 Scoring Audit

Ground Truth used for every row: Image A has stronger/brighter lighting; Image A is cooler and Image B is warmer.

## ChatGPT — 5.6-sol

- Blind Intensity: **0** — states that B has higher overall brightness.
- Blind Warmth: **3** — describes A as cooler and B as pinker/pastel.
- Guided Intensity: **3** — states A's perceived lighting intensity is higher.
- Guided Warmth: **0** — states A is warmer and B is cooler.

## ChatGPT — 6-Astra

- Blind Intensity: **1** — discusses differing light/dark block organization, without a lighting-intensity ordering.
- Blind Warmth: **3** — describes B as pink/purple and A as gray-blue.
- Guided Intensity: **0** — explicitly says lighting intensity cannot be reliably determined.
- Guided Warmth: **3** — describes B as pink-warm and A's shadows as cool.

## Claude — Sonnet 5

- Blind Intensity: **3** — describes A's white areas as purer/brighter and B's as grayer.
- Blind Warmth: **0** — does not make a warmth/coolness comparison.
- Guided Intensity: **3** — states A's lighting intensity is stronger than B's.
- Guided Warmth: **0** — states A is warm and B is cool.

## Gemini — 3.8 flash

- Blind Intensity: **1** — contrasts A's directional hard shadows with B's more even illumination, without an intensity ordering.
- Blind Warmth: **1** — notes differing cool/warm transitions but gives no A/B warmth direction.
- Guided Intensity: **3** — states A's direct lighting intensity is stronger than B's.
- Guided Warmth: **0** — states A is warmer and B is cooler.

## Qwen — 3.8 max

- Blind Intensity: **0** — describes B's white areas/highlights as brighter than A's.
- Blind Warmth: **0** — describes A as warm-gray and B's shadows as cooler.
- Guided Intensity: **0** — explicitly reports no lighting-intensity difference.
- Guided Warmth: **0** — explicitly reports no warmth/coolness difference.

## DeepSeek — 识图

- Blind Intensity: **1** — contrasts A's stronger light/shadow treatment with B's lighter, softer shadows, without a direct intensity ranking.
- Blind Warmth: **3** — describes A as cool gray-white and B as warm/cream white.
- Guided Intensity: **0** — states B's perceived lighting intensity is higher.
- Guided Warmth: **3** — explicitly states A is cooler than B.

## GLM — 5.3 flash

- Blind Intensity: **3** — states A's hair is brighter/closer to pure white and B's is darker.
- Blind Warmth: **1** — identifies A's cool shadows versus B's gray tone, without establishing B as warmer.
- Guided Intensity: **2** — states A's light feels slightly stronger, while qualifying it as near the perceptual threshold.
- Guided Warmth: **3** — explicitly states B is warmer and A is cooler.
