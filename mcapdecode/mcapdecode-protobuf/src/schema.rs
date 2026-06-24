//! Convert a protobuf `FileDescriptorSet` into [`FieldDef`] schema.

use std::collections::HashSet;

use mcapdecode_core::{DataTypeDef, DecoderError, ElementDef, FieldDef, FieldDefs};
use prost_reflect::{DescriptorPool, FieldDescriptor, Kind, MessageDescriptor};

use crate::PresencePolicy;

/// Defensive absolute cap on schema-expansion depth, a backstop in case a
/// schema is deep but not strictly cyclic. The visited-set path-cycle guard is
/// the primary mechanism; this only guards against pathological nesting depth.
const MAX_SCHEMA_DEPTH: usize = 256;

/// Parse `schema_data` (a serialized `google.protobuf.FileDescriptorSet`) and
/// look up the [`MessageDescriptor`] for `schema_name`.
///
/// [`ProtobufDecoder`] and helper APIs converge here.
pub fn parse_message_descriptor(
    schema_name: &str,
    schema_data: &[u8],
) -> Result<MessageDescriptor, DecoderError> {
    let pool = DescriptorPool::decode(schema_data).map_err(|e| DecoderError::SchemaParse {
        schema_name: schema_name.to_string(),
        source: Box::new(e),
    })?;
    pool.get_message_by_name(schema_name)
        .ok_or_else(|| DecoderError::SchemaInvalid {
            schema_name: schema_name.to_string(),
            detail: format!("message descriptor not found: '{schema_name}'"),
        })
}

/// Derive [`FieldDefs`] from an already-resolved [`MessageDescriptor`].
///
/// Public entry point: seeds an empty path-cycle guard and delegates to the
/// recursive worker. Self-referential descriptors (e.g. protobuf's own
/// `DescriptorProto`, which contains `repeated DescriptorProto nested_type`)
/// would otherwise recurse forever and overflow the stack; the guard truncates
/// any message type already on the current expansion path to
/// [`DataTypeDef::Bytes`]. Non-recursive schemas are unaffected — a type is
/// only truncated when it is an ancestor of itself, so sibling fields of the
/// same (non-recursive) type still expand fully and the output stays
/// byte-identical to the unguarded behavior.
pub fn message_fields_to_field_defs(
    schema_name: &str,
    desc: &MessageDescriptor,
    policy: PresencePolicy,
) -> Result<FieldDefs, DecoderError> {
    let mut visiting = HashSet::new();
    message_fields_to_field_defs_guarded(schema_name, desc, policy, &mut visiting, 0)
}

/// Recursive worker for [`message_fields_to_field_defs`]. `visiting` holds the
/// fully-qualified names of the message types currently on the expansion path
/// (insert-on-entry / remove-on-exit), making it a *path*-cycle guard rather
/// than a global once-only set.
fn message_fields_to_field_defs_guarded(
    schema_name: &str,
    desc: &MessageDescriptor,
    policy: PresencePolicy,
    visiting: &mut HashSet<String>,
    depth: usize,
) -> Result<FieldDefs, DecoderError> {
    desc.fields()
        .map(|f| field_descriptor_to_field_def(schema_name, &f, policy, visiting, depth))
        .collect::<Result<Vec<_>, _>>()
        .map(Into::into)
}

fn field_descriptor_to_field_def(
    schema_name: &str,
    fd: &FieldDescriptor,
    policy: PresencePolicy,
    visiting: &mut HashSet<String>,
    depth: usize,
) -> Result<FieldDef, DecoderError> {
    let inner_dt = kind_to_data_type_def(schema_name, fd, policy, visiting, depth)?;

    let dt = if fd.is_list() {
        DataTypeDef::List(Box::new(ElementDef::new(inner_dt, false)))
    } else if fd.is_map() {
        let Kind::Message(entry_desc) = fd.kind() else {
            return Err(DecoderError::SchemaInvalid {
                schema_name: schema_name.to_string(),
                detail: format!(
                    "map field `{}` has non-message kind: {:?}",
                    fd.name(),
                    fd.kind()
                ),
            });
        };
        let key_field =
            entry_desc
                .get_field_by_name("key")
                .ok_or_else(|| DecoderError::SchemaInvalid {
                    schema_name: schema_name.to_string(),
                    detail: format!("map entry `{}` missing key field", fd.name()),
                })?;
        let value_field =
            entry_desc
                .get_field_by_name("value")
                .ok_or_else(|| DecoderError::SchemaInvalid {
                    schema_name: schema_name.to_string(),
                    detail: format!("map entry `{}` missing value field", fd.name()),
                })?;
        let key_dt = kind_to_data_type_def(schema_name, &key_field, policy, visiting, depth)?;
        let val_dt = kind_to_data_type_def(schema_name, &value_field, policy, visiting, depth)?;
        DataTypeDef::Map {
            key: Box::new(ElementDef::new(key_dt, false)),
            value: Box::new(ElementDef::new(val_dt, false)),
        }
    } else {
        inner_dt
    };

    let nullable = match policy {
        PresencePolicy::AlwaysDefault => false,
        PresencePolicy::PresenceAware => fd.supports_presence(),
    };
    Ok(FieldDef::new(fd.name(), dt, nullable))
}

fn kind_to_data_type_def(
    schema_name: &str,
    fd: &FieldDescriptor,
    policy: PresencePolicy,
    visiting: &mut HashSet<String>,
    depth: usize,
) -> Result<DataTypeDef, DecoderError> {
    let dt = match fd.kind() {
        Kind::Double => DataTypeDef::F64,
        Kind::Float => DataTypeDef::F32,
        Kind::Int32 | Kind::Sint32 | Kind::Sfixed32 => DataTypeDef::I32,
        Kind::Int64 | Kind::Sint64 | Kind::Sfixed64 => DataTypeDef::I64,
        Kind::Uint32 | Kind::Fixed32 => DataTypeDef::U32,
        Kind::Uint64 | Kind::Fixed64 => DataTypeDef::U64,
        Kind::Bool => DataTypeDef::Bool,
        Kind::String => DataTypeDef::String,
        Kind::Bytes => DataTypeDef::Bytes,
        Kind::Enum(_) => DataTypeDef::String,
        Kind::Message(msg_desc) => {
            let full_name = msg_desc.full_name().to_string();
            // Path-cycle guard: if this message type is already an ancestor on
            // the current expansion path, or we have hit the defensive depth
            // cap, truncate to an opaque `Bytes` leaf instead of recursing
            // (a self-referential descriptor would otherwise overflow the
            // stack). The truncation leaf needs no `mcapdecode-core` change.
            if depth >= MAX_SCHEMA_DEPTH || visiting.contains(&full_name) {
                DataTypeDef::Bytes
            } else {
                visiting.insert(full_name.clone());
                let fields = message_fields_to_field_defs_guarded(
                    schema_name,
                    &msg_desc,
                    policy,
                    visiting,
                    depth + 1,
                );
                visiting.remove(&full_name);
                DataTypeDef::Struct(fields?)
            }
        }
    };
    Ok(dt)
}
