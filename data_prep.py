import os
import glob
import xml.etree.ElementTree as ET
import pandas as pd

def parse_medquad(data_dir, max_pairs=None):
    xml_files = glob.glob(os.path.join(data_dir, '**', '*.xml'), recursive=True)
    print(f"Found {len(xml_files)} XML files.")
    
    qa_data = []
    
    for file in xml_files:
        try:
            tree = ET.parse(file)
            root = tree.getroot()
            
            # The structure is usually <Document><QAPairs><QAPair>...
            for qa in root.findall('.//QAPair'):
                question_node = qa.find('Question')
                answer_node = qa.find('Answer')
                
                if question_node is not None and answer_node is not None:
                    q_text = question_node.text.strip() if question_node.text else ""
                    a_text = answer_node.text.strip() if answer_node.text else ""
                    
                    if q_text and a_text:
                        qa_data.append({
                            'Question': q_text,
                            'Answer': a_text
                        })
                        
                        if max_pairs and len(qa_data) >= max_pairs:
                            return pd.DataFrame(qa_data)
        except Exception as e:
            print(f"Error parsing {file}: {e}")
            
    return pd.DataFrame(qa_data)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_pairs", type=int, default=10000, help="Max pairs to extract")
    args = parser.parse_args()
    
    data_dir = 'data/MedQuAD'
    print(f"Parsing MedQuAD dataset from {data_dir} (max_pairs={args.max_pairs})...")
    df = parse_medquad(data_dir, max_pairs=args.max_pairs)
    
    print(f"Extracted {len(df)} Q&A pairs.")
    df.to_csv('medquad.csv', index=False)
    print("Saved to medquad.csv")
