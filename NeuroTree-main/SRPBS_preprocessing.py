import os
from os.path import join, exists
import re
import numpy as np
import pandas as pd
import nibabel as nib 
from nilearn.maskers import NiftiLabelsMasker

def process_srpbs_with_custom_masks(base_dir, masks_dir, output_dir, participants_file):
    print(f"Reading tracking matrix from {participants_file}...")
    df = pd.read_csv(participants_file, sep="\t")
    
    extracted_ts_dir = join(output_dir, "extracted_timeseries")
    os.makedirs(extracted_ts_dir, exist_ok=True)
    df.to_csv(join(output_dir, "metadata.csv"), index=False)
    
    subject_masks_folder = join(masks_dir, "AALmasks", "aal116_per_subject")
    
    success_count = 0
    
    print("\nBeginning brain extraction loop using multi-volume sequence...")
    for idx, row in df.iterrows():
        sub_id = row['participant_id']
        
        out_path = join(extracted_ts_dir, f"{sub_id}_timeseries.txt")
        if exists(out_path):
            success_count += 1 
            continue
            
        rsfmri_folder = join(base_dir, "data", sub_id, "rsfmri")
        if not exists(rsfmri_folder):
            print(f"[{idx+1}/{len(df)}] Skipping {sub_id}: 'rsfmri' directory missing at {rsfmri_folder}")
            continue
            
        vol_files = [f for f in os.listdir(rsfmri_folder) if f.startswith('vol_')]
        if not vol_files:
            print(f"[{idx+1}/{len(df)}] Skipping {sub_id}: No 'vol_' files found in rsfmri folder.")
            continue
            
        vol_files.sort(key=lambda f: [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', f)])
        
        custom_mask_file = join(subject_masks_folder, f"{sub_id}.nii.gz")
        if not exists(custom_mask_file):
            print(f"[{idx+1}/{len(df)}] Skipping {sub_id}: Custom mask file missing at {custom_mask_file}")
            continue
            
        print(f"[{idx+1}/{len(df)}] Processing {sub_id} ({len(vol_files)} volumes) with custom mask...")
    
        open_streams = []
        try:
            loaded_volumes = []
            for f in vol_files:
                full_vol_path = join(rsfmri_folder, f)
                
                f_stream = open(full_vol_path, 'rb')
                open_streams.append(f_stream)
                
                img = nib.Nifti1Image.from_stream(f_stream)
                loaded_volumes.append(img)
            
            masker = NiftiLabelsMasker(
                labels_img=custom_mask_file, 
                standardize=True, 
                detrend=True,
                memory="nilearn_cache",
                memory_level=1
            )
            
            timeseries = masker.fit_transform(loaded_volumes)
            
            for stream in open_streams:
                stream.close()
            open_streams = []
            
            np.savetxt(out_path, timeseries)
            
            print(f"--> Successfully saved: {sub_id}_timeseries.txt")
            success_count += 1
            
        except Exception as e:
            for stream in open_streams:
                try: stream.close()
                except: pass
            print(f"Failed processing {sub_id} due to error: {e}")
            
    print(f"\nFinished! Extracted {success_count} text profiles into: {extracted_ts_dir}")

if __name__ == "__main__":
    RAW_SRPBS_FOLDER  = "/work/hdd/bevh/data/fMRI/public/SRPBS_OPEN/SRPBS_OPEN"
    MASKS_FOLDER      = "/work/hdd/bevh/data/fMRI/public/SRPBS_OPEN_Masks"
    PARTICIPANTS_TSV  = "/work/hdd/bevh/data/fMRI/public/SRPBS_OPEN/SRPBS_OPEN/participants.tsv"  
    OUTPUT_DIRECTORY  = "./datasets/SRPBS_AAL_OUT"
    
    process_srpbs_with_custom_masks(RAW_SRPBS_FOLDER, MASKS_FOLDER, OUTPUT_DIRECTORY, PARTICIPANTS_TSV)