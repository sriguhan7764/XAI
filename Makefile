.PHONY: install train run clean all

install:
	pip install -r requirements.txt

train:
	cd /Users/pavanpradeep/Downloads/Xai && python src/model_training.py

run:
	streamlit run app/main.py --server.port=8501

clean:
	rm -rf models/shap_values models/*.pkl data/processed

all: install train run
