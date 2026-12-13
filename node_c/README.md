# Node C · Interface/HMI — 김하영 (2023270837)

IMU 제스처 리모컨(k-NN/MLP), IMU 기반 서보 보정, 운영 통계, 하트비트 감시, 결함 주입 도구, 통합 시험 총괄

## 파일
| 파일 | 내용 | 요구사항 |
|---|---|---|
| protocol.py | 팀 공용 메시지 표·encode·Parser (node_a/protocol.py와 같은 파일) | COM-1 |
| link.py | 헤더 동기화, 체크섬 오류 NACK, ACK 300 ms × 재전송 2회, 중복 SEQ, HEARTBEAT 1 s / 3회 누락, 결함 주입(FaultInjector) | COM-2~5 |
| imu.py | MPU-9250 초기화(WHO_AM_I·SLEEP 해제·DLPF·50 Hz·풀스케일), 14바이트 버스트, 상보필터 | IMU-1, IMU-6 |
| imu_check.py · imu_tilt.py | 50 Hz dt 분포, 상보필터 확인 | IMU-2, IMU-6 |
| gesture_collect.py · gesture_train.py · gesture_live.py | 제스처 수집, k-NN vs MLP(NumPy), 실시간 인식(게이트·임계값·다수결·cooldown) | IMU-3~5 |
| servo_cal.py | CAL_SET 9점×3 → 경사하강법/polyfit → 검증 → CAL_COEF | ACT-4 |
| node_c.py | 메인: 제스처 송신, EVENT 통계, L2 감시, 키 s/c/t/f/x/p/q | IMU-5 |
| fault_test.py | 100패킷 결함 주입 시험 | COM-5 |
| send60.py · range_test.py | 범위 밖 ±60° 지령 시험 | 부록 C-2 |
| fake_b.py · tests/test_node_c.py | 가짜 Node B, PC 단위시험 | — |
| data/ · models/ · logs/ | 제스처 데이터, 학습 모델, 실행 로그 | — |
| results/ | 그래프, 1차 보정 원본, 결함 주입 C–B 대조표, 제스처 보고서 | 6장 |

## 실행 (항상 C 먼저, B 나중 — B는 부팅 3초 안에 C 하트비트가 없으면 FAULT)
```bash
cd node_c && ./setup.sh                 # venv + requirements (smbus2, pyserial, numpy)
python tests/test_node_c.py             # ALL PASS 확인 (하드웨어 없이)
./run_servo_cal.sh                      # 보정 → "지금 Node B 를 켜세요" → B 실행 → Ctrl+C 하면 node_c.py
./run_node_c.sh                         # 보정이 이미 B에 저장된 경우
python fault_test.py -n 100 -p 0.1      # 결함 주입 시험 (node_c.py 끈 상태)
```
결선: C 물리 8(TX) → B 물리 29(RX, UART2), C 물리 10(RX) ← B 물리 7(TX), GND 공통. IMU: 1(3.3V)·3(SDA)·5(SCL)·6(GND).

## 주요 결과 (12/12 실측)
- 50 Hz 샘플링 dt 20.000 ± 0.002 ms
- 제스처(3명 276개): MLP 96.4%, k-NN 94.0% / 실시간 15/15, idle 5분 오트리거 1회
- 서보 보정(1차, 11:42 선정): angle = 0.0925·pulse − 137.13, 검증 RMSE 4.55° → 2.54°
- 결함 주입(실제 L2, 100패킷·10%): 손상 11/11 검출, 99/100 전달, 오동작 0
