"""
Step 1 (text experiment): describe each strawberry's image-derived phenotypes in 3-4 words.

Port of the description cells of numericToText.ipynb. The phenotype rows come from the image
experiment, so the descriptions are generated from numbers, not from images.

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10
Requires: OPENAI_API_KEY in the environment; Shared/fullPhenotypes.csv (Image experiment step 03)
Output:   Text experiment/textPhenotypes.csv (columns: LWR, B, G, R, Redness, Description, AI_Description)
"""
import os
import sys

import pandas as pd

TEXT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TEXT_DIR)
from text_utils import (CHAT_MODEL, DESCRIPTION_PROMPT, TEXT_PHENOTYPES_PATH,  # noqa: E402
                        describe_phenotypes, get_openai_client)
from data_utils import PHENOTYPES_PATH  # noqa: E402  (shared phenotypes in Shared/; text_utils sets the path)


def main():
    phenotypes = pd.read_csv(PHENOTYPES_PATH)
    phenotypes["Description"] = phenotypes.apply(describe_phenotypes, axis=1)

    client = get_openai_client()

    def ai_description(text):
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": DESCRIPTION_PROMPT},
                    {"type": "text", "text": "Description: " + text},
                ],
            }],
        )
        return response.choices[0].message.content

    phenotypes["AI_Description"] = phenotypes["Description"].apply(ai_description)
    phenotypes.to_csv(TEXT_PHENOTYPES_PATH, index=False)
    print(f"Wrote {TEXT_PHENOTYPES_PATH} with shape {phenotypes.shape}")


if __name__ == "__main__":
    main()
