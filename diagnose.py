from security.rbac import create_user
from security.rbac import AccessLevel as RBACAccessLevel
from rag.knowledge_base import AccessLevel as KBAccessLevel

user = create_user('test', 'public', 'general')

# Get one allowed level
rbac_level = list(user.allowed_access_levels)[0]
print(f'RBAC level module : {type(rbac_level).__module__}')
print(f'RBAC level value  : {rbac_level.value!r}')

# Get one doc level
from rag.knowledge_base import get_all_documents
docs = get_all_documents()
doc_level = docs[0].access_level
print(f'Doc  level module : {type(doc_level).__module__}')
print(f'Doc  level value  : {doc_level.value!r}')

# Direct comparison
print(f'Same class?       : {type(rbac_level) is type(doc_level)}')
print(f'Value match?      : {rbac_level.value == doc_level.value}')
print(f'Direct equality?  : {rbac_level == doc_level}')
print(f'In set?           : {doc_level in user.allowed_access_levels}')
