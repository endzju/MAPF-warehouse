class Container:
    def __init__(self, id: int, label: str, weight: float = 10):
        self._id = id
        self._label = label
        self.weight = weight

    @property
    def id(self) -> int:
        return self._id

    @property
    def label(self) -> str:
        return self._label

    def to_dict(self) -> dict:
        return {"id": self._id, "label": self._label, "weight": self.weight}

    @classmethod
    def from_dict(cls, data: dict) -> "Container":
        return cls(data["id"], data["label"], data.get("weight", 10))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Container):
            return NotImplemented
        return self._id == other._id

    def __hash__(self) -> int:
        return hash(self._id)

    def __repr__(self) -> str:
        return f"Container(id={self._id}, label={self._label!r})"
