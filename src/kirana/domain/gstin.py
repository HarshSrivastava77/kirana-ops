import re

STATE_CODES: dict[str, str] = {
    "01": "Jammu and Kashmir",
    "02": "Himachal Pradesh",
    "03": "Punjab",
    "04": "Chandigarh",
    "05": "Uttarakhand",
    "06": "Haryana",
    "07": "Delhi",
    "08": "Rajasthan",
    "09": "Uttar Pradesh",
    "10": "Bihar",
    "11": "Sikkim",
    "12": "Arunachal Pradesh",
    "13": "Nagaland",
    "14": "Manipur",
    "15": "Mizoram",
    "16": "Tripura",
    "17": "Meghalaya",
    "18": "Assam",
    "19": "West Bengal",
    "20": "Jharkhand",
    "21": "Odisha",
    "22": "Chhattisgarh",
    "23": "Madhya Pradesh",
    "24": "Gujarat",
    "25": "Daman and Diu",
    "26": "Dadra and Nagar Haveli and Daman and Diu",
    "27": "Maharashtra",
    "28": "Andhra Pradesh (old)",
    "29": "Karnataka",
    "30": "Goa",
    "31": "Lakshadweep",
    "32": "Kerala",
    "33": "Tamil Nadu",
    "34": "Puducherry",
    "35": "Andaman and Nicobar Islands",
    "36": "Telangana",
    "37": "Andhra Pradesh",
    "38": "Ladakh",
    "97": "Other Territory",
}

_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_PATTERN = re.compile(r"[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]")


def _checksum(prefix: str) -> str:
    total = 0
    for index, char in enumerate(prefix):
        product = _ALPHABET.index(char) * (1 + index % 2)
        total += product // 36 + product % 36
    return _ALPHABET[(36 - total % 36) % 36]


def is_valid_gstin(s: str) -> bool:
    return _PATTERN.fullmatch(s) is not None and s[:2] in STATE_CODES and s[-1] == _checksum(s[:14])


def make_gstin(state_code: str, pan: str, entity: str = "1") -> str:
    if state_code not in STATE_CODES:
        raise ValueError("Invalid GST state code")
    if re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", pan) is None:
        raise ValueError("Invalid PAN format")
    if re.fullmatch(r"[1-9A-Z]", entity) is None:
        raise ValueError("Invalid GST entity code")
    prefix = f"{state_code}{pan}{entity}Z"
    return prefix + _checksum(prefix)


def state_of(gstin: str) -> str:
    if not is_valid_gstin(gstin):
        raise ValueError("Invalid GSTIN")
    return STATE_CODES[gstin[:2]]
