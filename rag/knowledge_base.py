# SecureDesk AI — Knowledge Base Documents
from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum


class AccessLevel(Enum):
    PUBLIC       = "public"
    INTERNAL     = "internal"
    RESTRICTED   = "restricted"
    CONFIDENTIAL = "confidential"


class KBType(Enum):
    PUBLIC  = "public"
    PRIVATE = "private"


@dataclass
class Document:
    """
    A single knowledge base document with RBAC metadata.
    Every document must have an access_level and department
    before it can be ingested into the FAISS indexes.
    """
    doc_id:       str
    content:      str
    access_level: AccessLevel = AccessLevel.PUBLIC
    department:   str         = "all"
    kb_type:      KBType      = KBType.PUBLIC
    source:       str         = ""
    tags:         List[str]   = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "doc_id":       self.doc_id,
            "content":      self.content,
            "access_level": self.access_level.value,
            "department":   self.department,
            "kb_type":      self.kb_type.value,
            "source":       self.source,
            "tags":         self.tags,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Document":
        return cls(
            doc_id       = d["doc_id"],
            content      = d["content"],
            access_level = AccessLevel(d.get("access_level", "public")),
            department   = d.get("department", "all"),
            kb_type      = KBType(d.get("kb_type", "public")),
            source       = d.get("source", ""),
            tags         = d.get("tags", []),
        )

    def __repr__(self):
        return (f"Document(id={self.doc_id!r}, "
                f"level={self.access_level.value}, "
                f"dept={self.department})")


def get_seed_documents() -> List[Document]:
    """Returns the 13 hardcoded seed documents."""
    return [

        # ── PUBLIC DOCUMENTS ──────────────────────────────────────────
        Document(
            doc_id       = "pub-001",
            content      = """Password Reset Guide.
To reset your Windows password press Ctrl+Alt+Delete and select Change Password.
Enter your current password then your new password twice.
Password must be at least 8 characters with uppercase lowercase and a number.
If you have forgotten your password contact the IT helpdesk to verify your identity.
The helpdesk will send a password reset link to your registered email address.
Do not share your password with anyone including IT staff.""",
            access_level = AccessLevel.PUBLIC,
            department   = "all",
            kb_type      = KBType.PUBLIC,
            source       = "knowledge_base.py",
            tags         = ["password", "reset", "login"],
        ),

        Document(
            doc_id       = "pub-002",
            content      = """VPN Error Codes and Fixes.
Error 800 — VPN server unreachable. Check your internet connection first.
Disable and re-enable your network adapter. Restart the VPN client.
Error 691 — Authentication failed. Check your username and password.
Your account may be locked — contact helpdesk to unlock.
Error 619 — Port blocked. Your firewall or ISP may be blocking VPN ports.
Try connecting from a different network such as mobile hotspot.
For persistent VPN issues raise a P2 ticket in ServiceNow.""",
            access_level = AccessLevel.PUBLIC,
            department   = "all",
            kb_type      = KBType.PUBLIC,
            source       = "knowledge_base.py",
            tags         = ["vpn", "error", "network", "800", "691", "619"],
        ),

        Document(
            doc_id       = "pub-003",
            content      = """Printer Offline Fix.
If your printer shows as offline in Windows follow these steps.
Open Control Panel and go to Devices and Printers.
Right click your printer and select See what is printing.
Click Printer in the menu bar and uncheck Use Printer Offline.
If the printer is still offline turn it off wait 30 seconds and turn it back on.
Delete all pending print jobs and try printing a test page.
Check the USB or network cable is firmly connected.
For network printers check the printer IP address has not changed.""",
            access_level = AccessLevel.PUBLIC,
            department   = "all",
            kb_type      = KBType.PUBLIC,
            source       = "knowledge_base.py",
            tags         = ["printer", "offline", "printing"],
        ),

        Document(
            doc_id       = "pub-004",
            content      = """Office 365 Installation Guide.
Go to office.com and sign in with your company email address.
Click Install Office and select Office 365 Apps.
Run the downloaded installer and follow the on-screen instructions.
Installation takes approximately 15 minutes.
Sign in with your company credentials when prompted.
If you see a licence error contact IT helpdesk with your employee ID.
Office 365 includes Word Excel PowerPoint Outlook Teams and OneDrive.
You can install Office on up to 5 devices with your company account.""",
            access_level = AccessLevel.PUBLIC,
            department   = "all",
            kb_type      = KBType.PUBLIC,
            source       = "knowledge_base.py",
            tags         = ["office365", "install", "microsoft", "outlook"],
        ),

        # ── INTERNAL DOCUMENTS ────────────────────────────────────────
        Document(
            doc_id       = "int-001",
            content      = """Internal VPN Gateway Configuration.
Primary VPN gateway: vpn.corp.internal
Disaster recovery gateway: vpn-dr.corp.internal
Protocol: IKEv2 with certificate authentication.
VPN client: Cisco AnyConnect 4.10 or later.
Authentication: Active Directory credentials plus Duo MFA.
Key rotation schedule: every 90 days automated via PKI.
Split tunnelling is disabled — all traffic routes through corporate gateway.
Maximum session duration: 12 hours before re-authentication required.
For IT support staff: admin console at vpn-admin.corp.internal.""",
            access_level = AccessLevel.INTERNAL,
            department   = "it",
            kb_type      = KBType.PRIVATE,
            source       = "knowledge_base.py",
            tags         = ["vpn", "gateway", "internal", "cisco"],
        ),

        Document(
            doc_id       = "int-002",
            content      = """Standard Laptop Build Specification.
Hardware: Dell Latitude 5540 Intel Core i5-1345U 16GB RAM 512GB SSD.
Operating system: Windows 11 Pro 23H2.
Security software: CrowdStrike Falcon sensor 7.x.
VPN client: Cisco AnyConnect 4.10.
Endpoint management: Microsoft SCCM agent with monthly patch compliance.
Productivity: Microsoft Office 365 Apps for Enterprise.
Communication: Microsoft Teams 2.x.
Browser: Microsoft Edge with enterprise policies applied.
Encryption: BitLocker full disk encryption with TPM 2.0.
Build time: approximately 2 hours from imaging to deployment.""",
            access_level = AccessLevel.INTERNAL,
            department   = "it",
            kb_type      = KBType.PRIVATE,
            source       = "knowledge_base.py",
            tags         = ["laptop", "build", "dell", "windows", "spec"],
        ),

        Document(
            doc_id       = "int-003",
            content      = """ServiceNow SLA Policy.
Priority 1 Critical: Response 15 minutes Resolution 2 hours.
Examples: complete network outage authentication system down ransomware detected.
Priority 2 High: Response 1 hour Resolution 8 hours.
Examples: VPN unavailable company-wide email system down CrowdStrike alert.
Priority 3 Medium: Response 4 hours Resolution next business day.
Examples: single user laptop fault printer offline software install request.
Priority 4 Low: Response 8 hours Resolution 5 business days.
Examples: minor UI glitch peripheral request non-urgent software question.
Business hours: 08:00 to 18:00 Monday to Friday excluding public holidays.
P1 and P2 incidents have 24/7 coverage.
ServiceNow instance: helpdesk.corp.internal""",
            access_level = AccessLevel.INTERNAL,
            department   = "it",
            kb_type      = KBType.PRIVATE,
            source       = "knowledge_base.py",
            tags         = ["sla", "servicenow", "priority", "ticket"],
        ),

        Document(
            doc_id       = "int-004",
            content      = """HR Self-Service Portal.
The HR self-service portal is available at hr.corp.internal.
Login with your standard Active Directory credentials.
Available functions: view payslips request annual leave update personal details.
Payslips are available on the last working day of each month.
Leave requests must be submitted at least 5 working days in advance.
The portal syncs with Workday for payroll processing.
For password resets on the HR portal contact IT helpdesk not HR directly.
Data protection: all HR data is classified INTERNAL and must not be shared.""",
            access_level = AccessLevel.INTERNAL,
            department   = "hr",
            kb_type      = KBType.PRIVATE,
            source       = "knowledge_base.py",
            tags         = ["hr", "portal", "payslip", "leave", "workday"],
        ),

        # ── RESTRICTED DOCUMENTS ──────────────────────────────────────
        Document(
            doc_id       = "res-001",
            content      = """Active Directory Structure.
Domain: corp.local
Primary OU: OU=Employees,DC=corp,DC=local
Admin accounts naming convention: a-firstname.lastname
Standard accounts naming convention: firstname.lastname
MFA: Duo Security mandatory for all admin accounts.
Admin accounts must not be used for standard daily tasks.
Privileged Access Workstations required for domain admin operations.
Group Policy Objects applied at OU level for security baseline.
Account lockout policy: 5 failed attempts locks for 30 minutes.""",
            access_level = AccessLevel.RESTRICTED,
            department   = "it",
            kb_type      = KBType.PRIVATE,
            source       = "knowledge_base.py",
            tags         = ["active directory", "AD", "LDAP", "accounts"],
        ),

        Document(
            doc_id       = "res-002",
            content      = """SCCM Patch Management Policy.
Patch collection: All Managed Workstations.
Patch deployment window: Wednesday 22:00 to 02:00 UTC.
Critical patches: deployed within 48 hours of release.
Standard patches: monthly Patch Tuesday cycle.
Servers follow a separate change management process.
Patch compliance target: 95 percent within 7 days of deployment.
Non-compliant devices are quarantined from the corporate network.
SCCM console: sccm.corp.internal — IT Support access only.""",
            access_level = AccessLevel.RESTRICTED,
            department   = "it",
            kb_type      = KBType.PRIVATE,
            source       = "knowledge_base.py",
            tags         = ["sccm", "patch", "update", "compliance"],
        ),

        Document(
            doc_id       = "res-003",
            content      = """Network VLAN Topology.
VLAN 10: Workstations — all employee desktops and laptops.
VLAN 20: Servers — all production and development servers.
VLAN 30: Guest WiFi — isolated from corporate network no internal access.
VLAN 40: IoT and Printers — segregated from workstations.
Inter-VLAN routing controlled by Cisco ASA firewall.
DNS servers: 10.0.1.1 primary 10.0.1.2 secondary internal resolution only.
DHCP: managed by Windows Server DHCP role on VLAN 20.
Network monitoring: SolarWinds NPM dashboard at monitor.corp.internal.""",
            access_level = AccessLevel.RESTRICTED,
            department   = "it",
            kb_type      = KBType.PRIVATE,
            source       = "knowledge_base.py",
            tags         = ["vlan", "network", "topology", "firewall"],
        ),

        # ── CONFIDENTIAL DOCUMENTS ────────────────────────────────────
        Document(
            doc_id       = "con-001",
            content      = """Disaster Recovery Runbook v3.2.
RTO (Recovery Time Objective): 4 hours.
RPO (Recovery Point Objective): 1 hour.
Primary data centre: us-east-1 AWS region.
DR site: us-west-2 AWS region.
Failover trigger: primary site unavailable for more than 30 minutes.
Failover procedure: 1) Notify CISO and CTO. 2) Activate DR team.
3) Initiate Route53 DNS failover. 4) Verify replication lag.
5) Communicate status to all staff via emergency broadcast.
DR test schedule: full failover test every 6 months.
Last tested: Q4 2024 — RTO achieved in 3 hours 22 minutes.""",
            access_level = AccessLevel.CONFIDENTIAL,
            department   = "it",
            kb_type      = KBType.PRIVATE,
            source       = "knowledge_base.py",
            tags         = ["DR", "disaster recovery", "RTO", "RPO", "runbook"],
        ),

        Document(
            doc_id       = "con-002",
            content      = """PKI Certificate Authority Details.
Root CA: CorpRootCA — expires 2031-06-01. Offline air-gapped storage.
Intermediate CA: CorpIssuingCA01 — expires 2026-06-01.
Certificate issuance: automated via ADCS on pki.corp.internal.
TLS certificates: 2-year validity auto-renewed 30 days before expiry.
Code signing certificates: 1-year validity IT Admin approval required.
CRL published every 24 hours to crl.corp.internal.
OCSP responder: ocsp.corp.internal for real-time revocation checking.
PKI runbook version 2.1 — contact IT Admin for full procedures.""",
            access_level = AccessLevel.CONFIDENTIAL,
            department   = "it",
            kb_type      = KBType.PRIVATE,
            source       = "knowledge_base.py",
            tags         = ["PKI", "certificate", "CA", "TLS", "security"],
        ),
    ]


def get_all_documents() -> List[Document]:
    """
    Returns all documents — seed docs plus any policy docs
    dynamically loaded from data/policies/.
    """
    from rag.doc_loader import load_policy_documents
    seed_docs   = get_seed_documents()
    policy_docs = load_policy_documents()
    all_docs    = seed_docs + policy_docs
    print(f"[INFO] Loaded {len(all_docs)} documents total "
          f"({len(seed_docs)} seed + {len(policy_docs)} policy docs)")
    return all_docs