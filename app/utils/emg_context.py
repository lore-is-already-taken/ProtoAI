# Import necessary modules and dependencies
import logging
import sys
from typing import Optional, Tuple

# Configure logging to output INFO level logs to stdout
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def get_emg_context(
    label_detected: str, cliente_de_prueba
) -> Optional[Tuple[str, str]]:
    """
    Retrieve EMG signal context based on the detected object label.
    Returns a tuple containing the EMG context string and the sources used.
    """
    tag_to_exercise = {
        "bottle": ["E2", "EA1"],
        "cup": ["E3", "EA2"],
        "phone": ["E5", "EA5"],
    }

    label = label_detected.lower()
    matched_exercises = next(
        (e for k, e in tag_to_exercise.items() if k in label), None
    )

    if not matched_exercises:
        # Log a warning if no EMG mapping is found for the detected label
        logger.warning(f"⚠️ No EMG mapping for label: '{label_detected}'")
        return None

    context_lines = []
    used_sources = set()

    # Query each collection efficiently using Firestore's where clause
    for collection_name in ["emg_signals", "emg_signals_db2"]:
        # Use Firestore query to filter documents by exercise field
        query = cliente_de_prueba.db.collection(collection_name).where(
            "exercise", "in", matched_exercises
        )
        docs = query.stream()

        for doc in docs:
            emg_data = doc.to_dict()
            subject = emg_data.get("subject", "unknown")
            shape = emg_data.get("shape", [])
            emg_channels = emg_data.get("emg_by_channel", {})

            # Build a summary of available EMG channels
            all_channels = [
                f"ch{i}: {emg_channels.get(f'ch{i}', [])[:3]}"
                for i in range(len(emg_channels))
            ]
            context_lines.append(
                f"- {collection_name.upper()} / Subject {subject}, shape {shape}, "
                + " | ".join(all_channels)
            )
            used_sources.add(collection_name.upper())

    if not context_lines:
        # Log a warning if no EMG documents are found for the matched exercises
        logger.warning(f"⚠️ No EMG document found for exercises: {matched_exercises}")
        return None

    # Format EMG context string for further processing
    emg_context = (
        f"Exercises {', '.join(matched_exercises)} matched to the detected object.\n"
        "EMG signals were retrieved from the following sources:\n"
        + "\n".join(context_lines)
        + "\nUse this signal information to refine the hand movement instruction."
    )

    return emg_context, ", ".join(sorted(used_sources))
