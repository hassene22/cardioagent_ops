import requests
import json

audio_path = 'data/train/abnormal/112_1306243000964_A.wav'
with open(audio_path, 'rb') as f:
    files = {'file': ('112_1306243000964_A.wav', f, 'audio/wav')}
    data = {'prompt': 'Le patient peut-il pratiquer de la course a pied intensive ou un marathon ?'}
    r = requests.post('http://localhost:8501/api/execute-pipeline', files=files, data=data, timeout=60)
    print('Status:', r.status_code)
    try:
        res = r.json()
        print('Pipeline Status:', res.get('status'))
        print('Guardrail Verdict Safe:', res.get('guardrail_verdict', {}).get('is_safe'))
        artifacts = res.get('artifacts', {})
        print('Has Mel-spectrogram Base64:', bool(artifacts.get('melspectrogram', {}).get('image_base64')))
        
        final_report = artifacts.get('final_report', {})
        print('\nConsensus Diagnosis:', final_report.get('consensus_diagnosis'))
        print('Recommended Steps:', final_report.get('recommended_clinical_steps'))

        notebooks = artifacts.get('notebook_models', {})
        print('\nNotebook Models Consensus Agreement:', notebooks.get('ensemble_agreement'))
        for k, v in notebooks.get('predictions', {}).items():
            print(f"  - {k} ({v.get('origin')}): {v.get('predicted_class')} (Confidence: {v.get('confidence')})")

        three_llms = artifacts.get('three_llms_deliberation', [])
        print('\n--- 3 LLMs Deliberation ---')
        for agent in three_llms:
            print(f"\n==================== [{agent.get('agent_role')}] ====================")
            print(f"Engine/Model: {agent.get('model_name')}")
            for finding in agent.get('findings', []):
                print(f"Response:\n{finding}\n")
    except Exception as e:
        print('Error:', e)
