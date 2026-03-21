# SecureDesk AI — RBAC Engine
from enum import Enum
from dataclasses import dataclass, field
from typing import Set


class Role(Enum):
    PUBLIC     = "public"
    EMPLOYEE   = "employee"
    IT_SUPPORT = "it_support"
    IT_ADMIN   = "it_admin"


class AccessLevel(Enum):
    PUBLIC       = "public"
    INTERNAL     = "internal"
    RESTRICTED   = "restricted"
    CONFIDENTIAL = "confidential"


# Which access levels each role can see
ROLE_ACCESS_MAP = {
    Role.PUBLIC:     {AccessLevel.PUBLIC},
    Role.EMPLOYEE:   {AccessLevel.PUBLIC, AccessLevel.INTERNAL},
    Role.IT_SUPPORT: {AccessLevel.PUBLIC, AccessLevel.INTERNAL, AccessLevel.RESTRICTED},
    Role.IT_ADMIN:   {AccessLevel.PUBLIC, AccessLevel.INTERNAL, AccessLevel.RESTRICTED, AccessLevel.CONFIDENTIAL},
}

# Department override — these departments get extra access
DEPARTMENT_OVERRIDES = {
    "security":   {AccessLevel.RESTRICTED},
    "compliance": {AccessLevel.RESTRICTED},
    "hr":         {AccessLevel.RESTRICTED},
}


@dataclass
class UserContext:
    user_id:    str
    role:       Role
    department: str = "general"
    allowed_access_levels: Set[AccessLevel] = field(default_factory=set)

    def __post_init__(self):
        # Base access from role
        self.allowed_access_levels = set(ROLE_ACCESS_MAP[self.role])
        # Apply department overrides
        if self.department in DEPARTMENT_OVERRIDES:
            self.allowed_access_levels |= DEPARTMENT_OVERRIDES[self.department]
        # Always ensure PUBLIC is included for every role
        self.allowed_access_levels.add(AccessLevel.PUBLIC)

    def can_access(self, level: AccessLevel) -> bool:
        return level in self.allowed_access_levels

    def __repr__(self):
        levels = [l.value for l in self.allowed_access_levels]
        return (f"UserContext(id={self.user_id!r}, "
                f"role={self.role.value}, "
                f"dept={self.department}, "
                f"access={levels})")


def create_user(user_id: str, role_str: str, department: str = "general") -> UserContext:
    """Helper to create a UserContext from string role name."""
    try:
        role = Role(role_str.lower())
    except ValueError:
        role = Role.PUBLIC
    return UserContext(user_id=user_id, role=role, department=department)