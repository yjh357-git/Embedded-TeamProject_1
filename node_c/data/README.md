제스처 데이터 (IMU-3)

4종: idle / shake(좌우 2~3회) / circle(원 1개) / tap(아래로 짧게 1회)
윈도우: 1.5초 = 50 Hz × 75샘플 × 6축(ax, ay, az, gx, gy, gz), gestures/<이니셜>/<라벨>_<번호>.npy
수집: python gesture_collect.py --who <이니셜> --label <라벨> --reps <개수>

hy(김하영): 클래스당 40개 (이상 샘플 hy/idle_004·015·017·020 학습에서 제외 → 156개)
kj, yj: 클래스당 15개씩 60개
합계 276개 (클래스당 69개)

환경: 손에 쥔 브레드보드(MPU-9250), 앉은 자세, 실내
