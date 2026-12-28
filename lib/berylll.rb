# frozen_string_literal: true

require_relative "berylll/version"
require_relative "berylll/basis"
require_relative "berylll/gso"

module Berylll
  class Error < StandardError; end
  # Your code goes here...
  
  def self.basis(*rows)
    Basis.new(rows)
  end

  def self.gso(*basis)
    GSO.new(basis)
  end
end
