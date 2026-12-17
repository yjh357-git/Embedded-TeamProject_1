샘플 클래스
0 pen(볼펜-5개(다른종류)) / 1 paper(종이--작게구김, 크게구김, 작은 포스트잇, 큰 포스트잇, 인쇄종이(A5)) / 2 battery(서로다른 라벨 건전지(AAA, AA) 5개) / 3 empty(빈 검사대-원목상판(제외)-어두움/밝음, 시트상판-어두움/밝음, 교내)

조명-자연광(조명off)/스탠드/천장조명/어두움

수시로 여러 환경에서 촬영후 학습.

test데이터, 검증데이터는 따로 수집 후 보관.

실행방법

1. 해당 파일을 모두 ~/teamproject 안에 이동

2. dtparam=uart0=on 으로 UART활성화(재부팅)

3. 회로도와 동일하게 회로 결선

4 - 1 성능확인 (ai_lab_env 가상환경 활성화)
python3 34_digits_cnn_live.py bench 로 성능 확인

4 - 2 실제 구동
python3 35_integrated_node.py --th 0.45 로 실제 구동

