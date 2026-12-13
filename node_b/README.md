# Node B · Track A

Raspberry Pi 5, Raspberry Pi OS Trixie, Python 3. gpio, spi, dialout 그룹 사용.

`/boot/firmware/config.txt`의 [all] 설정

```ini
dtparam=spi=on
dtparam=uart0=on
dtoverlay=uart2-pi5
dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4
```

직렬 로그인 콘솔을 끄고 재부팅한다. 가상환경은 --system-site-packages로 OS의 GPIO·SPI·UART 패키지를 사용한다.

- 설치　`bash node_b/setup.sh`
- 실행　`bash node_b/run_node_b.sh`
- ADC 1,000회 측정　`bash node_b/run_node_b.sh --adc-test`
- 종료　Ctrl+C

A와 C의 하트비트를 먼저 켠다. 보정 파일이 없으면 C에서 CAL_SET과 CAL_COEF를 보낸다. 시작할 때 1초간 스틱을 놓는다. 아래 1초로 시작하고 위로 밀어 분류한다. 비상정지 후 원인을 제거하고 버튼을 다시 2초 이상 눌렀다 뗀다.

RGB의 R·G·B는 각각 물리 11·13·16번이다. 공통 −는 rgb_common_anode를 false, 공통 +는 true로 둔다. 서보 신호는 32번, 전원은 과제 SYS-5에 따라 외부 5~6 V와 공통 GND를 사용한다.
