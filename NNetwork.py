import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

def draw_neural_net(ax, left, right, bottom, top, layer_sizes):
    n_layers = len(layer_sizes)
    v_spacing = (top - bottom)/float(max(layer_sizes))
    h_spacing = (right - left)/float(n_layers - 1)
    for n, layer_size in enumerate(layer_sizes):
        layer_top = v_spacing*(layer_size - 1)/2.0 + (top + bottom)/2.0
        for m in range(layer_size):
            ax.add_artist(plt.Circle((n*h_spacing + left, layer_top - m*v_spacing),
                                     v_spacing/6, color='lightblue', ec='black', zorder=4))
            if n > 0:
                for o in range(layer_sizes[n-1]):
                    prev_layer_top = v_spacing*(layer_sizes[n-1] - 1)/2.0 + (top + bottom)/2.0
                    line = plt.Line2D([(n-1)*h_spacing + left, n*h_spacing + left],
                                      [prev_layer_top - o*v_spacing, layer_top - m*v_spacing],
                                      c='gray', alpha=0.6)
                    ax.add_artist(line)

# -----------------------------
# Figure 생성
# -----------------------------
fig = plt.figure(figsize=(8,6))

# 1) 신경망 그림용 axes
ax1 = fig.add_axes([0.05, 0.35, 0.9, 0.6])
ax1.axis('off')
draw_neural_net(ax1, .1, .9, .1, .9, [3, 4, 2])
ax1.set_title("신경망 구조 예시", fontsize=14)

# 2) 설명용 axes
ax2 = fig.add_axes([0.05, 0.05, 0.9, 0.25])
ax2.axis('off')

# 각 층 설명 텍스트 (폭을 좁혀서 줄바꿈)
ax2.text(0.05, 0.6, 
         "입력층 (Input Layer)\n• 외부 데이터를 받는 층\n• 예: 이미지 픽셀값,\n  키·몸무게, 센서값",
         fontsize=9, va='top', multialignment='left', color='blue')

ax2.text(0.30, 0.6, 
         "은닉층 (Hidden Layer)\n• 입력층 정보를 가중치와 활성화 함수로 변환\n• 비선형 변환으로 복잡한 패턴 학습",
         fontsize=9, va='top', multialignment='left', color='green')

ax2.text(0.68, 0.6, 
         "출력층 (Output Layer)\n• 학습 결과를 출력\n• 예: 분류 문제에서 각 클래스 확률 출력",
         fontsize=9, va='top', multialignment='left', color='red')

plt.show()
