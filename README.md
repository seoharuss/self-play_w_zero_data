# R-Zero

'/R-Zero'에 R-Zero 논문 구현이 있음. baseline 중 하나.

# R-Quest

'/R-Quest'에 R-Quest 논문 구현이 있음. baseline 중 하나.

# R-Diverse

'/R-Diverse'에 R-Diverse 논문 구현이 있음. baseline 중 하나.

# R-Palette-Ours

'R-Palette-Ours'에 우리 방법 구현이 있음.

## 설명

제목: **R-Palette: Diversifying Self-Play Reasoning via Prompt Evolution**

We repurpose prompt evolution from finding an optimal instruction to maintaining a diverse population of problem-generating instructions that collectively expand the reasoning skills acquired through self-play.

"Single instruction에서 sampling을 아무리 늘리더라도 reasoning skill coverage가 포화되지만, 여러 evolved instructions를 사용하면 이전에 생성하지 못했던 유형의 문제가 나온다."는 발견이 나오면, 좋은 스토리가 된다.

동일한 question-generation budget (x 축)에서 single instruction은 skill coverage가 포화되고, evolved instruction pool은 새로운 영역을 계속 발견한다는 걸 보여주는 그래프 (y축을 어떻게 할지는 고민 필요)가 있으면 좋음.

- Within-instruction diversity: 같은 instruction 아래서 다양한 문제를 sampling하는 능력
-Between-instruction diversity: 서로 다른 instruction이 새로운 reasoning skill을 유도하는 능력

정보이론적으로, H(Z) = H(Z|inst) + I(Z;inst) [즉, R-diverse 및 R-Quest는 H(Z|inst)를 크게 하려고 하는데, 우리는 I(Z;inst), insrtuction이 달라질 때 생성되는 question 분포가 얼마나 달라지는지, 도 optimize해서 H(Z)를 크게 하려고 한다.]

Observation

Single-instruction question generation suffers from limited exploration of the reasoning skill space.

Insight

Diversifying generation instructions can expose complementary reasoning skills that are difficult to discover through repeated sampling from a fixed instruction.
