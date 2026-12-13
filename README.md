# Motor Health Monitoring

## 1. 프로젝트 소개

**산업용 전동기의 삼상 전류 기반 AI 상태 진단 프로그램 개발**

산업용 전동기의 삼상 전류 신호를 분석하여 정상 및 고장 의심 상태를 판별하는 프로그램이다.

시간 및 주파수 영역의 신호처리를 통해 17개의 특징을 추출하고, Logistic Regression을 이용하여 전동기의 상태를 진단한다. 단순 RMS 임계값 방식과 AI 모델의 성능을 비교하여 머신러닝 적용 효과를 확인하였다.

사용자는 CSV 파일을 입력하여 진단 결과와 전류 파형, FFT 및 PSD 그래프를 확인할 수 있다.

### 주요 기능

- 삼상 전류 CSV 입력 및 유효성 검사
- 시간·주파수 영역 특징 추출
- Logistic Regression 기반 AI 상태 진단
- RMS 임계값 기반 상태 진단 및 결과 비교
- CLI 및 Tkinter 기반 GUI
- 전류 파형, FFT, PSD 시각화
- 그래프 저장 및 진단 처리 시간 측정

## 2. 연계 강의 및 응용 내용

| 연계 강의 | 응용 내용 |
|---|---|
| 7강 Machine Learning | Logistic Regression, Sigmoid, Binary Cross Entropy, 이진 분류 |
| 12강 Git | 기능 단위 커밋, 소스 코드 및 개발 이력 관리 |

강의에서 학습한 머신러닝 분류 알고리즘을 실제 산업설비 계측 데이터에 적용하였다. 시간·주파수 특징 추출, 데이터 표준화, 클래스 가중치 설정 및 판정 임계값 최적화를 통해 강의 내용을 확장하였다.

모델 학습에는 scikit-learn의 Logistic Regression과 L-BFGS 최적화 알고리즘을 사용하였다. 저장된 모델의 파라미터를 이용한 수식 기반 추론과 라이브러리 추론의 일치 여부도 검증하였다.

## 3. 개발 환경

| 항목 | 환경 및 버전 |
|---|---|
| OS | Windows |
| IDE | Visual Studio Code |
| Language | Python 3.14.5 |
| NumPy | 2.5.5 |
| Pandas | 3.1.2 |
| SciPy | 1.18.1 |
| scikit-learn | 1.10.0 |
| Matplotlib | 3.11.2 |
| Joblib | 1.6.0 |
| GUI | Tkinter |
| Version Control | Git / GitHub |

전체 Python 패키지 및 버전 정보는 `requirements.txt`에 기록하였다.

## 4. 설치 및 실행 방법

### 4.1 라이브러리 설치

Python 3.14.5 설치 후 `requirements.txt`가 위치한 프로젝트 폴더에서 다음 명령어를 실행한다.

```powershell
python -m pip install -r requirements.txt
```

GUI 실행을 위해 Tkinter가 포함된 Python 환경이 필요하다.

### 4.2 GUI 실행

GUI(Graphical User Interface)는 버튼과 마우스를 이용하여 조작하는 그래픽 기반 실행 방식이다.

```powershell
python gui.py
```

1. Browse 버튼을 통해 분석할 CSV 파일을 선택한다.
2. Diagnose 버튼을 눌러 상태 진단을 실행한다.
3. AI 진단 결과, RMS 기준선 판정, 주요 특징값 및 처리 시간을 확인한다.
4. 전류 파형, FFT 및 PSD 그래프를 확인한다.
5. 필요한 경우 그래프를 확대하거나 이미지로 저장한다.

### 4.3 CLI 실행

CLI(Command Line Interface)는 터미널에서 명령어를 입력하여 프로그램을 실행하고 진단 결과를 확인하는 방식이다.

```powershell
python main.py "<CSV 파일 경로>"
```

GitHub 저장소 구조 기준 실행 예시:

```powershell
python main.py "data/demo/synthetic_normal_01.csv"
python main.py "data/demo/synthetic_fault_01.csv"
```

명령어 사용 방법:

```powershell
python main.py --help
```

CLI와 GUI는 동일한 특징 추출 및 AI 진단 알고리즘을 사용한다. CLI에서는 진단 결과와 주요 수치를 텍스트로 출력하며, GUI에서는 그래프를 함께 확인할 수 있다.

### 4.4 학습 모델

프로그램 실행에는 다음 모델 파일이 필요하다.

- `models/final_logistic_regression.joblib`
- `models/final_rms_baseline.json`

학습이 완료된 모델 파일을 함께 제공하므로 별도의 모델 재학습이나 AI-Hub 원본 데이터 다운로드 없이 시연용 합성 CSV를 이용하여 프로그램을 실행할 수 있다.

추가로 모델 파라미터 확인을 위한 JSON 파일과 고장 검출 우선 임계값을 적용한 비교 실험용 모델을 제공한다.

Joblib 모델은 신뢰할 수 있는 파일만 사용해야 한다.

## 5. 입력 데이터

### 5.1 실제 계측 데이터 출처

- 데이터셋: AI-Hub 기계시설물 고장 예지 센서
- 데이터셋 번호: 238
- 분석 대상: 정격출력 2.2 kW 전동기의 삼상 전류
- URL: https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=238

**본 프로젝트의 AI 모델 학습 및 공식 성능 평가는 실제 AI-Hub 전동기 계측 데이터를 기반으로 수행하였다.**

AI-Hub 원본 데이터는 데이터 이용 조건에 따라 제출물 및 GitHub 저장소에 포함하지 않는다.

실제 계측 데이터를 이용하여 프로그램을 실행하려면 다음 절차에 따라 데이터를 직접 확보해야 한다.

1. 위 AI-Hub 데이터셋 페이지에 접속한다.
2. 데이터 이용 신청 및 다운로드 절차를 진행한다.
3. Validation 데이터의 current 항목 중 2.2 kW 데이터를 다운로드한다.
4. 압축을 해제한 후 분석할 CSV 파일을 선택한다.
5. 해당 CSV 파일을 GUI 또는 CLI 프로그램에 입력한다.

### 5.2 입력 규격

| 항목 | 규격 |
|---|---|
| 파일 형식 | CSV |
| 데이터 열 | Time, R, S, T |
| 샘플링 주파수 | 2,000 Hz |
| 계측 시간 | 1초 |
| 샘플 수 | 2,000개 |
| 샘플링 간격 | 0.0005초 |

AI-Hub 원본 CSV 형식과 일반 CSV 형식을 지원한다. 입력 데이터의 수량, 시간 간격, 수치 유효성 및 상수 채널 여부를 검사한다.

파일명이나 파일명에 포함된 정상·고장 정보는 AI 판정에 사용하지 않는다.

### 5.3 시연용 합성 데이터

프로그램의 실행 편의를 위해 실제 계측 데이터와 동일한 입력 규격으로 생성한 합성 CSV 4개를 제공한다.

| 파일명 | AI 판정 |
|---|---|
| synthetic_normal_01.csv | Normal |
| synthetic_normal_02.csv | Normal |
| synthetic_fault_01.csv | Fault suspected |
| synthetic_fault_02.csv | Fault suspected |

위 판정은 기존 학습 모델을 이용한 실제 프로그램 실행 결과이다.

**합성 데이터는 프로그램의 입력, 진단 및 시각화 기능을 확인하기 위한 시연용 데이터이며, 실제 전동기에서 계측한 데이터가 아니다. AI 모델 학습 및 공식 성능 평가에도 사용하지 않았다.**

실제 계측 데이터로 프로그램을 시험하려면 5.1절의 AI-Hub 데이터셋을 직접 다운로드해야 한다.

## 6. 프로젝트 구조

| 파일 및 폴더 | 역할 |
|---|---|
| `main.py` | CLI 진단 프로그램 |
| `gui.py` | GUI 진단 프로그램 |
| `src/data_loader.py` | 전류 데이터 로딩 |
| `src/diagnostic_loader.py` | 진단 입력 규격 검사 |
| `src/time_features.py` | 시간 영역 특징 추출 |
| `src/frequency_features.py` | FFT, PSD 및 주파수 특징 추출 |
| `src/feature_extractor.py` | 시간·주파수 특징 통합 |
| `src/model_inference.py` | 모델 로딩 및 추론 |
| `src/diagnosis.py` | 통합 진단 알고리즘 |
| `src/visualization.py` | 진단 결과 시각화 |
| `src/model_metrics.py` | 분류 성능 지표 계산 |
| `src/model_evaluation.py` | 모델 성능 평가 |
| `scripts/` | 데이터 전처리, 모델 학습, 개선 및 평가 |
| `models/` | 학습 완료 모델 및 비교 실험용 모델 |
| `data/demo/` | 시연용 합성 CSV |
| `requirements.txt` | Python 의존성 |
| `.gitignore` | Git 추적 제외 규칙 |

## 7. 진단 알고리즘

### 7.1 전체 처리 과정

```text
삼상 전류 CSV 입력
        |
데이터 로딩 및 유효성 검사
        |
시간 / 주파수 영역 특징 추출
        |
     17개 특징
        |
RMS 기준선 / Logistic Regression
        |
정상 또는 고장 의심 판정
        |
진단 결과 출력 및 GUI 시각화
```

### 7.2 특징 추출

| 구분 | 특징 | 개수 |
|---|---|---:|
| 시간 영역 | 각 상의 RMS, Peak, 표준편차 | 9 |
| 시간 영역 | 평균 RMS, 상간 RMS 편차율 | 2 |
| 주파수 영역 | 지배 주파수, PSD 전체 적분값 | 2 |
| 주파수 영역 | 60 Hz, 저주파, 홀수 고조파, 고주파 대역 전력 비율 | 4 |
| 합계 | | 17 |

시간 영역에서는 전류의 크기와 상간 편차를 분석한다. 주파수 영역에서는 FFT와 PSD를 이용하여 기본 주파수 및 고조파 성분의 특성을 분석한다.

### 7.3 RMS 기준선

평균 RMS를 이용하여 정상 및 고장 의심 상태를 분류한다.

- 판정 임계값: 2.4944096365475175
- 평균 RMS가 임계값 이하이면 고장 의심으로 판정한다.

해당 기준은 학습 데이터에서 결정한 경험적 분류 기준으로, 모든 전동기에 적용되는 물리적 고장 기준은 아니다.

### 7.4 Logistic Regression

17개 입력 특징은 서로 다른 단위와 수치 범위를 가지므로 StandardScaler를 이용하여 표준화한다. 학습 데이터에서 구한 각 특징의 평균과 표준편차를 기준으로 특징값을 변환한 후 Logistic Regression 모델에 입력한다.

| 모델 설정 | 값 |
|---|---|
| Class weight | balanced |
| Solver | lbfgs |
| L2 regularization parameter (alpha) | 1.0 |
| Max iterations | 2000 |
| Random state | 42 |
| Classification threshold | 0.58 |

Sigmoid 함수를 통해 계산된 고장 클래스 점수가 0.58 이상이면 고장 의심으로 판정한다.

실제 진단 과정에서도 모델 학습 당시의 표준화 파라미터와 학습된 가중치를 그대로 사용한다.

## 8. 데이터 전처리 및 모델 학습

원본 전류 데이터의 유효성 검사, 상수 채널 및 정확 중복 파형 제거를 수행하였다. 추정 측정 회차를 고려하여 내부 학습 및 검증 데이터를 분할하고, 학습 데이터와 평가 데이터 간 정확히 동일한 파형이 존재하지 않는지 확인하였다.

| 데이터 구성 | 파일 수 |
|---|---:|
| 원본 2.2 kW 전류 데이터 | 343,744 |
| 전처리 후 고유 파형 | 304,045 |
| 최종 주 학습 데이터 | 253,492 |
| 기본 공식 Validation | 29,741 |
| 별도 보류 데이터 | 20,812 |

내부 학습 데이터와 내부 검증 데이터를 이용하여 모델 설정 및 판정 임계값을 결정한 후, 전체 주 학습 데이터로 최종 모델을 학습하였다.

공식 Validation 데이터는 최종 모델의 성능 평가에 사용하였으며 모델 학습 및 임계값 재조정에는 사용하지 않았다.

## 9. 실험 및 성능 평가

### 9.1 기본 공식 Validation 결과

평가 데이터: 실제 AI-Hub 계측 데이터 29,741개

| 평가 지표 | RMS 기준선 | 최종 LR |
|---|---:|---:|
| Accuracy | 69.26% | 85.28% |
| Balanced Accuracy | 68.76% | 84.10% |
| Recall | 67.69% | 81.57% |
| FNR | 32.31% | 18.44% |
| FPR | 30.17% | 13.36% |
| Macro F1 | 65.47% | 82.18% |
| ROC-AUC | 63.83% | 87.41% |

최종 AI 모델은 RMS 기준선 대비 Balanced Accuracy가 15.34%p 향상되었다.

고장 미탐은 2,564건에서 1,463건으로, 정상 오경보는 6,578건에서 2,914건으로 감소하였다.

### 9.2 판정 임계값 개선 실험

고장 미탐률을 줄이기 위해 클래스 가중치 및 판정 임계값에 따른 성능을 비교하였다.

| 평가 지표 | 기존 LR | Recall 우선 LR |
|---|---:|---:|
| Threshold | 0.58 | 0.527348 |
| Recall | 81.57% | 84.93% |
| FNR | 18.44% | 15.07% |
| FPR | 13.36% | 16.11% |
| Balanced Accuracy | 84.10% | 84.41% |

두 LR 판정 방식은 동일한 학습 모델을 사용하며 판정 임계값만 다르다.

임계값을 낮추면 고장 검출률이 증가하지만 정상 오경보도 증가한다. 최종 진단 프로그램에서는 기존 임계값 0.58을 유지하였다.

### 9.3 보완 평가

학습 데이터와 공통된 추정 측정 회차 및 기존 분석에 사용된 샘플을 모두 제외한 22,972개 파일에 대해서도 성능을 평가하였다.

| 평가 지표 | RMS 기준선 | 최종 LR | Recall 우선 LR |
|---|---:|---:|---:|
| Balanced Accuracy | 68.19% | 86.11% | 85.16% |
| Recall | 68.84% | 84.26% | 85.09% |
| FPR | 32.46% | 12.03% | 14.76% |

기본 평가와 보완 평가에서 모두 AI 모델의 Balanced Accuracy가 RMS 기준선보다 높게 나타났다.

Recall 85% 이상 및 FPR 15% 이하의 개선 목표는 일부 보완 평가 조건에서 달성하였으나 기본 공식 Validation에서는 달성하지 못하였다.

보완 평가 데이터는 기본 Validation의 부분집합이며 독립적인 시험 데이터는 아니다.

## 10. 프로그램 기능 및 실행 성능 검증

- 실제 정상 및 고장 전류 CSV 진단 시험
- 합성 CSV 4개 입력 및 진단 시험
- 잘못된 입력 형식에 대한 오류 처리 시험
- 저장 모델과 수식 기반 추론 결과 일치 검증
- 동일 입력에 대한 반복 진단 및 그래프 생성 시험

### 실행 성능

| 항목 | 측정 결과 |
|---|---:|
| 단일 CSV 진단 평균 | 19.492 ms |
| 단일 CSV 진단 중앙값 | 18.095 ms |
| 그래프 생성 및 렌더링 평균 | 648.924 ms |
| 최종 LR Joblib 파일 크기 | 4,186 B |

처리 시간은 동일한 실제 CSV 2개를 반복 실행하여 측정하였다. 단일 CSV 진단 시간은 초기 모델 로딩 및 그래프 시각화 시간을 제외한 결과이다.

### 모델 학습 및 평가 재현

데이터 전처리, AI 모델 학습 및 성능 평가에 사용한 주요 소스 코드는 `scripts/`에 포함되어 있다.

전체 학습 및 성능 평가를 재현하려면 AI-Hub 원본 데이터와 별도의 데이터 검증 및 전처리 결과가 필요하다.

완성된 진단 프로그램은 저장된 학습 모델을 사용하므로 전체 학습 데이터나 재학습 과정 없이 실행할 수 있다.

## 11. 프로젝트 한계 및 후속 연구

- 학습 데이터에 포함되지 않은 전동기 및 고장 유형에 대한 일반화 성능은 추가 검증이 필요하다.
- 전동기의 정격출력, 부하 및 운전 조건에 따라 전류 특징과 진단 성능이 달라질 수 있다.
- 정확 중복 파형 및 추정 회차를 고려하였으나 모든 데이터 간 의존성이 제거되었다고 단정할 수 없다.
- AI 모델의 출력 점수는 실제 고장 발생 확률이나 설비 안전성을 보장하지 않는다.
- 전류값은 데이터셋의 기록 스케일을 사용한다.
- 현재 프로그램은 저장된 CSV를 이용하는 오프라인 진단 프로그램이며 실시간 계측 및 고장 시점 예측은 구현 범위에 포함되지 않는다.

향후 실제 전동기 계측 환경과 연동하여 임베디드 기반 상태 진단으로 확장할 수 있다.

## 12. AI 도구 활용 내역

- 사용 도구: OpenAI ChatGPT
- 활용 목적: 프로젝트 설계, 데이터 처리 방법 검토, Python 코드 작성 보조, 오류 분석, 알고리즘 설명 및 문서 작성 보조
- 검증 방법: 실제 코드 실행, 데이터 수량 및 중복 검사, 신호처리 알고리즘 시험, 직접 수식 기반 추론과 라이브러리 추론 비교, 모델 재로딩, 공식 데이터 성능 평가 및 GUI 기능 시험

## 13. GitHub 및 참고자료

### GitHub

https://github.com/jjjsayho/Motor_Health_Monitoring

### 참고자료

1. 소프트웨어랩 7강 Machine Learning 강의자료
2. 소프트웨어랩 12강 Git 강의자료
3. AI-Hub 기계시설물 고장 예지 센서 데이터  
   https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=238
4. 기계시설물 고장 예지 센서 데이터 구축 가이드라인 및 기술보고서
5. scikit-learn 공식 문서 — LogisticRegression  
   https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
6. SciPy 공식 문서 — Signal Processing  
   https://docs.scipy.org/doc/scipy/tutorial/signal.html